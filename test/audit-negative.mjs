// Negative tests: prove the leakage auditor actually catches violations,
// rather than always returning PASS. Each test corrupts a copy of the pool and
// asserts the audit flips to failure.

import { LAKES, TILE } from '../src/constants.mjs';
import { buildMasters, buildTrainingPool, auditLeakage, cropFromMaster, buildTiles } from '../src/dataset.mjs';
import { seedFrom } from '../src/rng.mjs';

const masters = buildMasters();
const holdoutId = 'qinghai';
const base = buildTrainingPool(masters, holdoutId);

let failures = 0;
function check(name, cond, detail = '') {
  console.log(`  ${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? ' — ' + detail : ''}`);
  if (!cond) failures++;
}

console.log('baseline audit (clean pool):');
const clean = auditLeakage(masters, base, holdoutId);
check('clean pool passes', clean.ok === true, `structural=${clean.structuralViolations} exact=${clean.exactMatches}`);

// --- Test 1: inject a held-out crop as a base sample (lineage lies said qinghai)
console.log('test 1: held-out crop smuggled into a seat (lineage claims holdout lake):');
const poolT1 = structuredClonePool(base);
poolT1.seats[0].lineage[0] = { ...poolT1.seats[0].lineage[0], lakeId: holdoutId };
const a1 = auditLeakage(masters, poolT1, holdoutId);
check('structural violation detected', a1.structuralViolations > 0 && a1.ok === false, `violations=${a1.structuralViolations}`);

// --- Test 2: byte-identical crop planted in the training hashes
// Simulate by pasting a hold-out crop onto the exact pixel position of a
// training lake's tile, so the auditor's per-tile crop hash collides.
console.log('test 2: hold-out crop copied into a training lake master:');
const poisoned = cloneMasters(masters);
const vLake = base.trainLakeIds[0];
const victimTile = poisoned[vLake].tiles[0];
const copy = cropFromMaster(masters[holdoutId], 96, 96); // a hold-out crop
for (let row = 0; row < TILE; row++) {
  const dst = ((victimTile.y + row) * 720 + victimTile.x) * 3;
  poisoned[vLake].rgb.set(copy.subarray(row * TILE * 3, row * TILE * 3 + TILE * 3), dst);
}
// the auditor scores against each master's tile set, so refresh the poisoned
// lake's tiles from its (now corrupted) pixels
poisoned[vLake].tiles = buildTiles(poisoned[vLake]);
const poolT2 = buildTrainingPool(poisoned, holdoutId);
const a2 = auditLeakage(poisoned, poolT2, holdoutId);
check('byte-identical copy detected', a2.exactMatches > 0 && a2.ok === false, `exact=${a2.exactMatches}`);

// --- Test 3: sibling master identical (whole hold-out lake duplicated into train set)
console.log('test 3: hold-out master duplicated as a training lake:');
const dup = cloneMasters(masters);
dup[base.trainLakeIds[0]] = {
  ...dup[base.trainLakeIds[0]],
  rgb: Uint8ClampedArray.from(masters[holdoutId].rgb),
};
const a3 = auditLeakage(dup, buildTrainingPool(dup, holdoutId), holdoutId);
check('identical sibling master detected', a3.siblingMasterIdentical === true && a3.ok === false);

// --- Test 4: clean pool still passes after the machinery above
console.log('test 4: clean pool re-audited:');
const again = auditLeakage(masters, base, holdoutId);
check('clean pool still passes', again.ok === true);

function structuredClonePool(pool) {
  return {
    holdoutId: pool.holdoutId,
    trainLakeIds: pool.trainLakeIds.slice(),
    seed: pool.seed,
    norm: pool.norm,
    seats: pool.seats.map((s) => ({
      ...s,
      X: s.X.slice(),
      y: s.y.slice(),
      lineage: s.lineage.map((x) => ({ ...x })),
    })),
  };
}

function cloneMasters(src) {
  const out = {};
  for (const id of Object.keys(src)) {
    out[id] = {
      ...src[id],
      rgb: Uint8ClampedArray.from(src[id].rgb),
      classMap: Uint8Array.from(src[id].classMap),
      tiles: src[id].tiles,
    };
  }
  return out;
}

console.log(`\n${failures === 0 ? 'ALL NEGATIVE TESTS PASS' : failures + ' TEST(S) FAILED'}`);
process.exitCode = failures === 0 ? 0 : 1;
