// Training orchestration for the two execution modes.
//
// A step draws a batch that interleaves the four seat streams (20 samples each
// per step, cycling seats). Per-seat shard gradients are summed in fixed seat
// order 0->1->2->3 and applied with the SAME momentum rule in both modes, so
// centralized and parallel produce bit-identical weights.
//
// centralized: this thread computes the four shards in a for-loop.
// parallel:    four worker threads compute the four shards concurrently.

import os from 'node:os';
import { Worker } from 'node:worker_threads';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { TRAIN, CLASS_COUNT, FEATURE_COUNT, SEATS } from './constants.mjs';
import {
  paramLayout,
  createWeights,
  makeScratch,
  accumulateShard,
  reduceSeatGradients,
  applyUpdate,
  modelSeed,
} from './model.mjs';
import { mulberry32, seedFrom } from './rng.mjs';

const WORKER_PATH = path.join(path.dirname(fileURLToPath(import.meta.url)), 'train-worker.mjs');
const BATCH_PER_SEAT = TRAIN.batchSize / SEATS; // 20

// Epoch 1 uses base crops (real grid tiles); later epochs are their
// deterministic augmented copies. A slot is {from, count} in a shuffle order
// computed identically on both sides so the parallel workers agree.
function buildSchedule(seats, seed) {
  const steps = Math.ceil(seats[0].n / TRAIN.batchSize);
  const schedule = [];
  for (let epoch = 0; epoch < TRAIN.epochs; epoch++) {
    const orders = seats.map((seat, s) => {
      const rand = mulberry32(seedFrom('order', seed, epoch, seat.lakeId, s));
      let pool;
      if (epoch === 0) {
        // first pass over real grid crops only (no augmentation yet)
        pool = Array.from({ length: seat.nBase }, (_, i) => i);
      } else {
        pool = [];
        for (let i = 0; i < seat.n; i++) pool.push(i);
      }
      for (let i = pool.length - 1; i > 0; i--) {
        const j = (rand() * (i + 1)) | 0;
        const t = pool[i];
        pool[i] = pool[j];
        pool[j] = t;
      }
      return Uint32Array.from(pool);
    });

    const batches = [];
    for (let step = 0; step < steps; step++) {
      // Interleave seats: each batch has 20 samples from every seat, cycling
      // the starting seat so no seat is systematically first or last.
      const shards = [];
      for (let s = 0; s < SEATS; s++) {
        const seat = s;
        const order = orders[seat];
        const per = order.length;
        const from = ((step + s) * BATCH_PER_SEAT) % per;
        const count = Math.min(BATCH_PER_SEAT, per);
        shards.push({ seat, order, from, count });
      }
      batches.push(shards);
    }
    schedule.push({ epoch, orders, batches, steps });
  }
  return schedule;
}

function scaleFactor(seats, shards) {
  let total = 0;
  for (const sh of shards) total += sh.count;
  return total;
}

export async function train({ pool, mode, onProgress = () => {} }) {
  const layout = paramLayout();
  const w = createWeights(layout, modelSeed(TRAIN.seed));
  const v = new Float64Array(layout.size);
  const scratch = makeScratch(layout);
  const schedule = buildSchedule(pool.seats, TRAIN.seed);

  const seatGrads = pool.seats.map(() => new Float64Array(layout.size));
  const gradSum = new Float64Array(layout.size);

  const workers = mode === 'parallel' ? await spawnWorkers(pool.seats, layout) : null;

  const startedAt = process.hrtime.bigint();
  let stepCount = 0;

  for (let e = 0; e < schedule.length; e++) {
    const { batches } = schedule[e];
    for (let b = 0; b < batches.length; b++) {
      const shards = batches[b];
      if (mode === 'centralized') {
        for (let s = 0; s < shards.length; s++) {
          const sh = shards[s];
          const seat = pool.seats[sh.seat];
          seatGrads[s].fill(0);
          accumulateShard(
            w,
            layout,
            seat.X,
            seat.y,
            sh.order,
            sh.from,
            sh.from + sh.count,
            seatGrads[s],
            scratch,
          );
        }
      } else {
        const results = await Promise.all(
          workers.map((worker, s) =>
            requestShard(worker, {
              w: Float64Array.from(w),
              order: shards[s].order,
              from: shards[s].from,
              count: shards[s].count,
              epoch: e,
              step: b,
            }),
          ),
        );
        for (let s = 0; s < results.length; s++) seatGrads[s].set(results[s].grad);
      }

      reduceSeatGradients(seatGrads, layout.size, gradSum);
      const total = scaleFactor(pool.seats, shards);
      applyUpdate(w, v, gradSum, layout, 1 / total, TRAIN.lr, TRAIN.momentum, TRAIN.l2);
      stepCount++;
    }
    onProgress({
      epoch: e + 1,
      epochs: TRAIN.epochs,
      steps: stepCount,
      elapsedMs: Number(process.hrtime.bigint() - startedAt) / 1e6,
    });
  }

  if (workers) for (const worker of workers) worker.terminate();

  const elapsedMs = Number(process.hrtime.bigint() - startedAt) / 1e6;
  return { weights: w, layout, elapsedMs, steps: stepCount };
}

async function spawnWorkers(seats, layout) {
  const workers = [];
  for (let s = 0; s < seats.length; s++) {
    const seat = seats[s];
    const worker = new Worker(WORKER_PATH, {
      workerData: {
        seat: s,
        lakeId: seat.lakeId,
        X: seat.X,
        y: seat.y,
        layout,
        train: TRAIN,
      },
    });
    await new Promise((resolve, reject) => {
      worker.once('message', resolve);
      worker.once('error', reject);
    });
    workers.push(worker);
  }
  return workers;
}

let requestSeq = 0;

function requestShard(worker, payload) {
  return new Promise((resolve, reject) => {
    const id = ++requestSeq;
    const onMessage = (msg) => {
      if (msg.reqId !== id) return;
      worker.off('message', onMessage);
      worker.off('error', onError);
      if (msg.error) reject(new Error(msg.error));
      else resolve(msg);
    };
    const onError = (err) => {
      worker.off('message', onMessage);
      worker.off('error', onError);
      reject(err);
    };
    worker.on('message', onMessage);
    worker.on('error', onError);
    // A copy of the current weights goes to the worker, which computes that
    // seat's shard gradient against them.
    worker.postMessage({ reqId: id, ...payload });
  });
}

export async function evaluate({ holdout, weights, layout, norm }) {
  const { predictFrom } = await import('./model.mjs');
  const { standardizeWithNorm } = await import('./dataset.mjs');
  const X = norm ? standardizeWithNorm(holdout.X, norm) : holdout.X;
  const preds = new Array(holdout.n);
  let correct = 0;
  let scoreSum = 0;
  for (let i = 0; i < holdout.n; i++) {
    const r = predictFrom(weights, layout, X, i * FEATURE_COUNT);
    const ok = r.pred === holdout.y[i];
    if (ok) correct++;
    scoreSum += r.score;
    preds[i] = {
      index: i,
      gx: holdout.tiles[i].gx,
      gy: holdout.tiles[i].gy,
      trueLabel: holdout.y[i],
      predLabel: r.pred,
      score: r.score,
      probs: r.probs,
      correct: ok,
    };
  }
  const accuracy = correct / holdout.n;
  const meanScore = scoreSum / holdout.n;
  // per-class recall for the confusion view
  const confusion = Array.from({ length: CLASS_COUNT }, () => new Array(CLASS_COUNT).fill(0));
  for (const p of preds) confusion[p.trueLabel][p.predLabel]++;
  return { predictions: preds, correct, total: holdout.n, accuracy, meanScore, confusion };
}
