// Tile-level feature extraction. Input is a TILE x TILE RGB crop.
//
// The descriptors are deliberately tint- and gain-invariant (ratios, dispersion
// coefficients, correlations, skew/kurtosis, autocorrelation, relative quadrant
// brightness). Each lake applies its own water colour, turbidity and exposure,
// so absolute colour is the one thing that must NOT drive the decision —
// otherwise a held-out lake is memorised by its sensor signature instead of its
// substrate texture. This is what lets leave-one-lake-out mean anything.

import { TILE, FEATURE_COUNT } from './constants.mjs';

const T = TILE;

export function extractFeatures(rgb) {
  const n = T * T;
  const lum = new Float64Array(n);
  let sumL = 0;
  for (let i = 0; i < n; i++) {
    const r = rgb[i * 3];
    const g = rgb[i * 3 + 1];
    const b = rgb[i * 3 + 2];
    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    lum[i] = l;
    sumL += l;
  }
  const meanL = sumL / n;
  const eps = 1e-6;
  let m2 = 0;
  let m3 = 0;
  let m4 = 0;
  for (let i = 0; i < n; i++) {
    const d = lum[i] - meanL;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  m2 /= n;
  m3 /= n;
  m4 /= n;
  const stdL = Math.sqrt(m2) || eps;
  const cv = stdL / (meanL + eps);
  const skew = m3 / (stdL * stdL * stdL + eps);
  const kurt = m4 / (m2 * m2 + eps) - 3;

  // gradient statistics (interior pixels)
  let sumGrad = 0;
  let sumGrad2 = 0;
  let gradCount = 0;
  for (let y = 1; y < T - 1; y++) {
    for (let x = 1; x < T - 1; x++) {
      const i = y * T + x;
      const gx = Math.abs(lum[i + 1] - lum[i - 1]) * 0.5;
      const gy = Math.abs(lum[i + T] - lum[i - T]) * 0.5;
      const g = gx + gy;
      sumGrad += g;
      sumGrad2 += g * g;
      gradCount++;
    }
  }
  const meanGrad = sumGrad / gradCount;
  const varGrad = Math.max(0, sumGrad2 / gradCount - meanGrad * meanGrad);
  const stdGrad = Math.sqrt(varGrad);
  const roughness = meanGrad / (meanL + eps);
  const gradCv = stdGrad / (meanGrad + eps);

  // 3x3 high-pass residual: how much of the variance is fine detail
  let hf = 0;
  let totalEnergy = 0;
  let lap = 0;
  for (let y = 1; y < T - 1; y++) {
    for (let x = 1; x < T - 1; x++) {
      const i = y * T + x;
      const box =
        (lum[i - T - 1] + lum[i - T] + lum[i - T + 1] +
          lum[i - 1] + lum[i] + lum[i + 1] +
          lum[i + T - 1] + lum[i + T] + lum[i + T + 1]) / 9;
      const res = lum[i] - box;
      hf += res * res;
      totalEnergy += (lum[i] - meanL) * (lum[i] - meanL);
      const lapV = 4 * lum[i] - lum[i - 1] - lum[i + 1] - lum[i - T] - lum[i + T];
      lap += lapV * lapV;
    }
  }
  const hfMean = Math.sqrt(hf / gradCount) / stdL;
  const hfRatio = hf / (totalEnergy + eps);
  const lapNorm = Math.sqrt(lap / gradCount) / (meanL + eps);

  // strong edges relative to the tile's own contrast
  const thresh = meanGrad * 2.4;
  let strong = 0;
  for (let y = 1; y < T - 1; y++) {
    for (let x = 1; x < T - 1; x++) {
      const i = y * T + x;
      const gx = Math.abs(lum[i + 1] - lum[i - 1]) * 0.5;
      const gy = Math.abs(lum[i + T] - lum[i - T]) * 0.5;
      if (gx + gy > thresh) strong++;
    }
  }
  const strongFrac = strong / gradCount;

  // channel correlations: texture coupling rather than absolute tint
  let mr = 0;
  let mg = 0;
  let mb = 0;
  for (let i = 0; i < n; i++) {
    mr += rgb[i * 3];
    mg += rgb[i * 3 + 1];
    mb += rgb[i * 3 + 2];
  }
  mr /= n;
  mg /= n;
  mb /= n;
  let covRG = 0;
  let covGB = 0;
  let vR = 0;
  let vG = 0;
  let vB = 0;
  for (let i = 0; i < n; i++) {
    const r = rgb[i * 3] - mr;
    const g = rgb[i * 3 + 1] - mg;
    const b = rgb[i * 3 + 2] - mb;
    covRG += r * g;
    covGB += g * b;
    vR += r * r;
    vG += g * g;
    vB += b * b;
  }
  const corrRG = covRG / (Math.sqrt(vR * vG) + eps);
  const corrGB = covGB / (Math.sqrt(vG * vB) + eps);

  // lag-1 autocorrelation, horizontal and vertical
  let acX = 0;
  let acY = 0;
  let acN = 0;
  for (let y = 0; y < T; y++) {
    for (let x = 0; x < T; x++) {
      const i = y * T + x;
      const d = lum[i] - meanL;
      if (x + 1 < T) acX += d * (lum[i + 1] - meanL);
      if (y + 1 < T) acY += d * (lum[i + T] - meanL);
      acN++;
    }
  }
  acX /= acN * m2;
  acY /= acN * m2;

  // quadrant relative brightness
  const half = T / 2;
  const q = [0, 0, 0, 0];
  const qn = [0, 0, 0, 0];
  for (let y = 0; y < T; y++) {
    for (let x = 0; x < T; x++) {
      const which = (y < half ? 0 : 2) + (x < half ? 0 : 1);
      q[which] += lum[y * T + x];
      qn[which]++;
    }
  }
  const qRel = q.map((v, i) => v / qn[i] / (meanL + eps) - 1);

  const f = new Float64Array(FEATURE_COUNT);
  f[0] = cv;
  f[1] = roughness;
  f[2] = gradCv;
  f[3] = strongFrac;
  f[4] = hfMean;
  f[5] = hfRatio;
  f[6] = corrRG;
  f[7] = corrGB;
  f[8] = skew;
  f[9] = kurt;
  f[10] = acX;
  f[11] = acY;
  f[12] = lapNorm;
  f[13] = qRel[0];
  f[14] = qRel[1];
  f[15] = qRel[2];
  f[16] = qRel[3];
  return f;
}

export function majorityClass(classMap, masterWidth, x, y, w, h) {
  const counts = [0, 0, 0, 0];
  for (let row = 0; row < h; row++) {
    const base = (y + row) * masterWidth + x;
    for (let col = 0; col < w; col++) counts[classMap[base + col]]++;
  }
  let best = 0;
  for (let c = 1; c < counts.length; c++) if (counts[c] > counts[best]) best = c;
  return { cls: best, counts };
}
