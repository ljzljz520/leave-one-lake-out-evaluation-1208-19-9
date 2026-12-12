// Four-seat training worker. One worker owns one training lake's feature
// matrix (its "seat") and computes that seat's shard gradient on demand. It is
// deliberately dumb: it applies the exact same accumulateShard routine the
// centralized path uses, so shard gradients are identical bit-for-bit.

import { parentPort, workerData } from 'node:worker_threads';
import { accumulateShard, makeScratch } from './model.mjs';

const { seat, lakeId, X, y, layout } = workerData;
const Xf = X instanceof Float64Array ? X : Float64Array.from(X);
const yf = y instanceof Uint8Array ? y : Uint8Array.from(y);
const scratch = makeScratch(layout);
const grad = new Float64Array(layout.size);

parentPort.postMessage({ ready: true, seat, lakeId });

parentPort.on('message', (msg) => {
  try {
    const w = msg.w instanceof Float64Array ? msg.w : Float64Array.from(msg.w);
    grad.fill(0);
    accumulateShard(w, layout, Xf, yf, msg.order, msg.from, msg.from + msg.count, grad, scratch);
    const out = grad.slice();
    parentPort.postMessage({ reqId: msg.reqId, grad: out }, [out.buffer]);
  } catch (err) {
    parentPort.postMessage({ reqId: msg.reqId, error: String(err && err.stack ? err.stack : err) });
  }
});
