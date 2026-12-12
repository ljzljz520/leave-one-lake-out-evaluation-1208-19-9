// Small softmax MLP (17 -> 32 -> 4) with momentum SGD.
//
// All state lives in flat typed arrays and the hot loop allocates nothing.
// Weight/gradient layout:
//   [W1 (hidden*feat), b1 (hidden), W2 (classes*hidden), b2 (classes)]
//
// IMPORTANT invariance contract: both training modes perform the SAME
// synchronous update. A step is defined as
//     gradSum = seat0 + seat1 + seat2 + seat3   (left-to-right, seat order)
//     w <- w + momentum*v - lr*(gradSum/scale)
// The centralized mode computes the four seat shards sequentially; the parallel
// mode fans the same four shards to four workers. Because the per-seat shard
// gradient and the reduction order are identical, the resulting models are
// bit-for-bit identical, not merely close.

import { FEATURE_COUNT, CLASS_COUNT, TRAIN } from './constants.mjs';
import { mulberry32, gaussian, seedFrom } from './rng.mjs';

export function paramLayout(feat = FEATURE_COUNT, hidden = TRAIN.hidden, classes = CLASS_COUNT) {
  const w1 = hidden * feat;
  const b1 = hidden;
  const w2 = classes * hidden;
  const b2 = classes;
  return {
    feat,
    hidden,
    classes,
    offW1: 0,
    offB1: w1,
    offW2: w1 + b1,
    offB2: w1 + b1 + w2,
    size: w1 + b1 + w2 + b2,
  };
}

export function createWeights(layout, seed) {
  const rand = mulberry32(seed);
  const w = new Float64Array(layout.size);
  const s1 = Math.sqrt(2 / layout.feat);
  const s2 = Math.sqrt(2 / layout.hidden);
  for (let i = layout.offW1; i < layout.offB1; i++) w[i] = gaussian(rand) * s1;
  for (let i = layout.offW2; i < layout.offB2; i++) w[i] = gaussian(rand) * s2;
  return w;
}

export function modelSeed(seed = TRAIN.seed) {
  return seedFrom('benthic-mlp', seed);
}

export function makeScratch(layout) {
  return {
    h: new Float64Array(layout.hidden),
    logits: new Float64Array(layout.classes),
    probs: new Float64Array(layout.classes),
    dlog: new Float64Array(layout.classes),
    dh: new Float64Array(layout.hidden),
  };
}

// Forward pass for sample starting at X[base..base+F].
export function forwardFrom(w, L, X, base, probs, s) {
  const { feat, hidden, classes, offW1, offB1, offW2, offB2 } = L;
  const h = s.h;
  const logits = s.logits;
  for (let j = 0; j < hidden; j++) {
    let acc = w[offB1 + j];
    const wbase = offW1 + j * feat;
    for (let k = 0; k < feat; k++) acc += w[wbase + k] * X[base + k];
    h[j] = acc > 0 ? acc : 0;
  }
  let maxLogit = -Infinity;
  for (let c = 0; c < classes; c++) {
    let acc = w[offB2 + c];
    const wbase = offW2 + c * hidden;
    for (let j = 0; j < hidden; j++) acc += w[wbase + j] * h[j];
    logits[c] = acc;
    if (acc > maxLogit) maxLogit = acc;
  }
  let sum = 0;
  for (let c = 0; c < classes; c++) {
    const e = Math.exp(logits[c] - maxLogit);
    probs[c] = e;
    sum += e;
  }
  for (let c = 0; c < classes; c++) probs[c] /= sum;
  return probs;
}

export function predictFrom(w, L, X, base) {
  const s = makeScratch(L);
  const probs = forwardFrom(w, L, X, base, s.probs, s);
  let pred = 0;
  for (let c = 1; c < L.classes; c++) if (probs[c] > probs[pred]) pred = c;
  let second = pred === 0 ? 1 : 0;
  for (let c = 0; c < L.classes; c++) {
    if (c === pred) continue;
    if (probs[c] > probs[second]) second = c;
  }
  return {
    probs: Array.from(probs),
    pred,
    score: probs[pred],
    second,
    margin: probs[pred] - probs[second],
  };
}

// Accumulate the shard gradient over order[start:end) into `grad` (pre-zeroed).
// Uses the given pre-update weights. Returns sample count.
export function accumulateShard(w, L, X, y, order, start, end, grad, s) {
  const { feat, hidden, classes, offW1, offB1, offW2, offB2 } = L;
  const { h, logits, probs, dlog, dh } = s;
  let count = 0;
  for (let oi = start; oi < end; oi++) {
    const si = order[oi];
    const base = si * feat;
    forwardFrom(w, L, X, base, probs, s);
    const label = y[si];
    for (let c = 0; c < classes; c++) dlog[c] = probs[c] - (c === label ? 1 : 0);
    for (let c = 0; c < classes; c++) {
      const d = dlog[c];
      const wbase = offW2 + c * hidden;
      for (let j = 0; j < hidden; j++) grad[wbase + j] += d * h[j];
      grad[offB2 + c] += d;
    }
    for (let j = 0; j < hidden; j++) {
      let acc = 0;
      for (let c = 0; c < classes; c++) acc += w[offW2 + c * hidden + j] * dlog[c];
      dh[j] = h[j] > 0 ? acc : 0;
    }
    for (let j = 0; j < hidden; j++) {
      const d = dh[j];
      if (d === 0) continue;
      const wbase = offW1 + j * feat;
      for (let k = 0; k < feat; k++) grad[wbase + k] += d * X[base + k];
      grad[offB1 + j] += d;
    }
    count++;
  }
  return count;
}

// Reduce seat gradients in fixed seat order (bit-identical across modes).
export function reduceSeatGradients(seatGrads, targetP, out) {
  out.fill(0);
  for (let s = 0; s < seatGrads.length; s++) {
    const g = seatGrads[s];
    for (let i = 0; i < targetP; i++) out[i] += g[i];
  }
  return out;
}

export function applyUpdate(w, v, gradSum, L, scale, lr, momentum, l2) {
  const { offB1, offW2, offB2, size } = L;
  for (let i = 0; i < size; i++) {
    let g = gradSum[i] * scale;
    // L2 regularisation on weight matrices only, not biases
    if (i < offB1 || (i >= offW2 && i < offB2)) g += l2 * w[i];
    const nv = momentum * v[i] - lr * g;
    v[i] = nv;
    w[i] += nv;
  }
}
