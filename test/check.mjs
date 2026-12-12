// End-to-end correctness check for the bench. Runs both training modes on
// every holdout lake and asserts the invariants the screen promises:
//   - leakage audit passes
//   - both modes pick exactly the same number of correct tiles
//   - per-tile score difference stays below 0.0005
//   - parallel run finishes 20 epochs within 15 s
//
// Usage: node test/check.mjs [holdoutId ...]

import { LAKES, TIME_LIMIT_MS, SCORE_TOLERANCE, TRAIN } from '../src/constants.mjs';
import { buildMasters, buildTrainingPool, buildHoldoutSet, auditLeakage } from '../src/dataset.mjs';
import { train, evaluate } from '../src/trainer.mjs';

function fmt(n, d = 4) {
  return Number(n).toFixed(d);
}

const only = process.argv.slice(2);
const targets = only.length ? only : LAKES.map((l) => l.id);

console.log('building masters…');
const tBuild = Date.now();
const masters = buildMasters({ log: (m) => console.log('  ' + m) });
console.log(`masters ready in ${Date.now() - tBuild}ms\n`);

let allOk = true;

for (const holdoutId of targets) {
  const lake = LAKES.find((l) => l.id === holdoutId);
  if (!lake) {
    console.error(`unknown lake ${holdoutId}`);
    allOk = false;
    continue;
  }
  const pool = buildTrainingPool(masters, holdoutId);
  const holdout = buildHoldoutSet(masters, holdoutId);
  const audit = auditLeakage(masters, pool, holdoutId);

  const central = await train({ pool, mode: 'centralized' });
  const parallel = await train({ pool, mode: 'parallel' });
  const evalC = await evaluate({ holdout, weights: central.weights, layout: central.layout, norm: pool.norm });
  const evalP = await evaluate({ holdout, weights: parallel.weights, layout: parallel.layout, norm: pool.norm });

  let maxDiff = 0;
  for (let i = 0; i < evalC.predictions.length; i++) {
    const a = evalC.predictions[i];
    const b = evalP.predictions[i];
    const d = Math.abs(a.score - b.score);
    if (d > maxDiff) maxDiff = d;
  }
  const weightsIdentical = central.weights.every((v, i) => Object.is(v, parallel.weights[i]));

  const ok =
    audit.ok &&
    evalC.correct === evalP.correct &&
    maxDiff < SCORE_TOLERANCE &&
    parallel.elapsedMs <= TIME_LIMIT_MS;

  if (!ok) allOk = false;

  console.log(`── ${lake.name} (${lake.id}) ──`);
  console.log(`  audit            : ${audit.ok ? 'PASS' : 'FAIL'} · structural=${audit.structuralViolations} exact=${audit.exactMatches} siblingIdentical=${audit.siblingMasterIdentical}`);
  console.log(`  train lakes      : ${pool.trainLakeIds.join(', ')}`);
  console.log(`  holdout tiles    : ${holdout.n}`);
  console.log(`  centralized      : correct=${evalC.correct}/${evalC.total} acc=${fmt(evalC.accuracy)} score=${fmt(evalC.meanScore)} ${fmt(central.elapsedMs, 1)}ms`);
  console.log(`  parallel (4 seats): correct=${evalP.correct}/${evalP.total} acc=${fmt(evalP.accuracy)} score=${fmt(evalP.meanScore)} ${fmt(parallel.elapsedMs, 1)}ms`);
  console.log(`  agreement        : correct-equal=${evalC.correct === evalP.correct} maxScoreDiff=${maxDiff.toExponential(2)} weightsIdentical=${weightsIdentical}`);
  console.log(`  time ≤ ${TIME_LIMIT_MS}ms     : ${parallel.elapsedMs <= TIME_LIMIT_MS ? 'PASS' : 'FAIL'} (${fmt(parallel.elapsedMs, 1)}ms)`);
  console.log(`  quota ${TRAIN.copiesPerTrainLake} copies/lake · ${TRAIN.epochs} epochs · batch ${TRAIN.batchSize}`);
  console.log(`  result           : ${ok ? 'PASS' : 'FAIL'}\n`);
}

process.exitCode = allOk ? 0 : 1;
