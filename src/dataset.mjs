// Dataset assembly: builds the five lake masters, extracts the 30x30 tile grid
// for each lake, and constructs the leave-one-lake-out training pool.
//
// RED LINE: the held-out lake is excluded by construction. Every training
// sample — base crop or augmented copy — carries a `sourceLake` lineage, and the
// pool is built exclusively from the four training lakes' masters. The held-out
// master is never read while building the pool. `auditLeakage` re-verifies this
// structurally and with a near-duplicate scan.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import crypto from 'node:crypto';

import {
  MASTER,
  TILE,
  STRIDE,
  GRID,
  CLASSES,
  LAKES,
  TRAIN,
  FEATURE_COUNT,
} from './constants.mjs';
import { generateLake } from './lakegen.mjs';
import { extractFeatures, majorityClass } from './features.mjs';
import { mulberry32, seedFrom, shuffleInPlace, clamp8 } from './rng.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const CACHE_DIR = path.join(ROOT, '.cache');
const CACHE_VERSION = 4;

function cachePath() {
  return path.join(CACHE_DIR, `masters-v${CACHE_VERSION}.json`);
}

export function buildTiles(master) {
  const tiles = [];
  for (let gy = 0; gy < GRID; gy++) {
    for (let gx = 0; gx < GRID; gx++) {
      const x = gx * STRIDE;
      const y = gy * STRIDE;
      const crop = new Uint8ClampedArray(TILE * TILE * 3);
      for (let row = 0; row < TILE; row++) {
        const src = ((y + row) * MASTER + x) * 3;
        crop.set(master.rgb.subarray(src, src + TILE * 3), row * TILE * 3);
      }
      const feat = extractFeatures(crop);
      const { cls, counts } = majorityClass(master.classMap, MASTER, x, y, TILE, TILE);
      tiles.push({ gx, gy, x, y, label: cls, counts, feat: Array.from(feat) });
    }
  }
  return tiles;
}

function loadCache() {
  try {
    const raw = JSON.parse(fs.readFileSync(cachePath(), 'utf8'));
    if (raw.version !== CACHE_VERSION) return null;
    const out = {};
    for (const lake of LAKES) {
      const entry = raw.lakes[lake.id];
      if (!entry) return null;
      out[lake.id] = {
        id: lake.id,
        width: MASTER,
        height: MASTER,
        rgb: new Uint8ClampedArray(Buffer.from(entry.rgb, 'base64')),
        classMap: new Uint8Array(Buffer.from(entry.classMap, 'base64')),
        tiles: entry.tiles.map((t) => ({ ...t, feat: Float64Array.from(t.feat) })),
      };
    }
    return out;
  } catch {
    return null;
  }
}

function saveCache(masters) {
  try {
    fs.mkdirSync(CACHE_DIR, { recursive: true });
    const lakes = {};
    for (const lake of LAKES) {
      const m = masters[lake.id];
      lakes[lake.id] = {
        rgb: Buffer.from(m.rgb.buffer, m.rgb.byteOffset, m.rgb.byteLength).toString('base64'),
        classMap: Buffer.from(m.classMap.buffer, m.classMap.byteOffset, m.classMap.byteLength).toString(
          'base64',
        ),
        tiles: m.tiles.map((t) => ({ ...t, feat: Array.from(t.feat) })),
      };
    }
    fs.writeFileSync(cachePath(), JSON.stringify({ version: CACHE_VERSION, lakes }));
  } catch (err) {
    // cache is an optimisation; a read-only FS should not break the bench
    console.warn('[dataset] cache write skipped:', err.message);
  }
}

export function buildMasters({ log = () => {}, useCache = true } = {}) {
  const cached = useCache ? loadCache() : null;
  if (cached) {
    log('从本地缓存载入 5 座湖泊母图');
    return cached;
  }
  const masters = {};
  for (const lake of LAKES) {
    const t0 = Date.now();
    const master = generateLake(lake);
    const tiles = buildTiles(master);
    masters[lake.id] = { id: lake.id, width: MASTER, height: MASTER, ...master, tiles };
    log(`生成 ${lake.name} 母图与 ${tiles.length} 个裁切 · ${Date.now() - t0}ms`);
  }
  saveCache(masters);
  return masters;
}

// ---- augmentation ---------------------------------------------------------

export function transformTile(crop, seed) {
  const rand = mulberry32(seed);
  const flipX = rand() < 0.5;
  const flipY = rand() < 0.5;
  const rot = (rand() * 4) | 0;
  const gain = 0.86 + rand() * 0.3;
  const gamma = 0.82 + rand() * 0.36;
  const noise = 1.2 + rand() * 4.5;
  const out = new Uint8ClampedArray(TILE * TILE * 3);
  const lut = new Uint8Array(256);
  for (let v = 0; v < 256; v++) {
    const g = Math.pow(v / 255, gamma) * 255 * gain;
    lut[v] = clamp8(g);
  }
  for (let y = 0; y < TILE; y++) {
    for (let x = 0; x < TILE; x++) {
      let sx = flipX ? TILE - 1 - x : x;
      let sy = flipY ? TILE - 1 - y : y;
      // rotate coordinates by rot * 90 degrees around the centre
      let rx = sx;
      let ry = sy;
      for (let r = 0; r < rot; r++) {
        const nx = TILE - 1 - ry;
        const ny = rx;
        rx = nx;
        ry = ny;
      }
      const src = (sy * TILE + sx) * 3;
      const dst = (y * TILE + x) * 3;
      const n = (rand() - 0.5) * noise;
      out[dst] = lut[clamp8(crop[src] + n)];
      out[dst + 1] = lut[clamp8(crop[src + 1] + n)];
      out[dst + 2] = lut[clamp8(crop[src + 2] + n)];
    }
  }
  return out;
}

export function cropFromMaster(master, x, y) {
  const crop = new Uint8ClampedArray(TILE * TILE * 3);
  for (let row = 0; row < TILE; row++) {
    const src = ((y + row) * MASTER + x) * 3;
    crop.set(master.rgb.subarray(src, src + TILE * 3), row * TILE * 3);
  }
  return crop;
}

// Build the pooled training set for a given holdout. Only training lakes are
// read. Returns per-seat feature matrices plus lineage metadata.
export function buildTrainingPool(masters, holdoutId, { seed = TRAIN.seed, copies = TRAIN.copiesPerTrainLake } = {}) {
  const trainLakeIds = LAKES.map((l) => l.id).filter((id) => id !== holdoutId);
  if (trainLakeIds.length !== 4) throw new Error('expected exactly four training lakes');
  if (trainLakeIds.includes(holdoutId)) throw new Error('holdout lake leaked into training list');

  const seats = trainLakeIds.map((lakeId, seatIndex) => {
    const lake = LAKES.find((l) => l.id === lakeId);
    const master = masters[lakeId];
    const baseTiles = master.tiles;
    const nBase = baseTiles.length;
    const nTotal = nBase + copies;
    const X = new Float64Array(nTotal * FEATURE_COUNT);
    const y = new Uint8Array(nTotal);
    const lineage = new Array(nTotal);

    for (let i = 0; i < nBase; i++) {
      const t = baseTiles[i];
      const f = t.feat;
      for (let k = 0; k < FEATURE_COUNT; k++) X[i * FEATURE_COUNT + k] = f[k];
      y[i] = t.label;
      lineage[i] = { lakeId, kind: 'base', gx: t.gx, gy: t.gy, x: t.x, y: t.y, copy: 0 };
    }
    for (let c = 0; c < copies; c++) {
      const idx = nBase + c;
      const pickRand = mulberry32(seedFrom('pick', seed, lakeId, c));
      const srcTile = baseTiles[(pickRand() * nBase) | 0];
      const crop = cropFromMaster(master, srcTile.x, srcTile.y);
      const aug = transformTile(crop, seedFrom('aug', seed, lakeId, c));
      const feat = extractFeatures(aug);
      for (let k = 0; k < FEATURE_COUNT; k++) X[idx * FEATURE_COUNT + k] = feat[k];
      y[idx] = srcTile.label;
      lineage[idx] = {
        lakeId,
        kind: 'copy',
        gx: srcTile.gx,
        gy: srcTile.gy,
        x: srcTile.x,
        y: srcTile.y,
        copy: c + 1,
      };
    }

    return { seat: seatIndex, lakeId, lakeName: lake.name, n: nTotal, nBase, copies, X, y, lineage };
  });

  // Standardise features using training-pool statistics ONLY (never the held-out
  // lake). This conditions the optimiser; it is applied identically in both
  // modes because it happens once, here, before training starts.
  const norm = computeNorm(seats);
  for (const seat of seats) applyNorm(seat.X, norm);

  return { holdoutId, trainLakeIds, seats, seed, norm };
}

// Standardise held-out features with training-pool statistics (never the
// held-out lake's own statistics) before evaluation.
export function standardizeWithNorm(X, norm) {
  const out = Float64Array.from(X);
  applyNorm(out, norm);
  return out;
}

function computeNorm(seats) {
  const mean = new Float64Array(FEATURE_COUNT);
  const std = new Float64Array(FEATURE_COUNT);
  let count = 0;
  for (const seat of seats) {
    const n = seat.n;
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < FEATURE_COUNT; k++) mean[k] += seat.X[i * FEATURE_COUNT + k];
      count++;
    }
  }
  for (let k = 0; k < FEATURE_COUNT; k++) mean[k] /= count;
  for (const seat of seats) {
    const n = seat.n;
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < FEATURE_COUNT; k++) {
        const d = seat.X[i * FEATURE_COUNT + k] - mean[k];
        std[k] += d * d;
      }
    }
  }
  for (let k = 0; k < FEATURE_COUNT; k++) std[k] = Math.sqrt(std[k] / count) || 1;
  return { mean, std };
}

function applyNorm(X, norm) {
  const n = X.length / FEATURE_COUNT;
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < FEATURE_COUNT; k++) {
      const idx = i * FEATURE_COUNT + k;
      const z = (X[idx] - norm.mean[k]) / norm.std[k];
      X[idx] = z > 4 ? 4 : z < -4 ? -4 : z;
    }
  }
}

// ---- holdout evaluation set ----------------------------------------------

export function buildHoldoutSet(masters, holdoutId) {
  const master = masters[holdoutId];
  const lake = LAKES.find((l) => l.id === holdoutId);
  const tiles = master.tiles;
  const X = new Float64Array(tiles.length * FEATURE_COUNT);
  const y = new Uint8Array(tiles.length);
  for (let i = 0; i < tiles.length; i++) {
    for (let k = 0; k < FEATURE_COUNT; k++) X[i * FEATURE_COUNT + k] = tiles[i].feat[k];
    y[i] = tiles[i].label;
  }
  return { lakeId: holdoutId, lakeName: lake.name, tiles, X, y, n: tiles.length };
}

// ---- leakage audit --------------------------------------------------------
//
// Two independent, deterministic pieces of evidence:
//   1. Structural lineage — every training sample (base crop or augmented copy)
//      records the lake it came from. The pool is built only from the four
//      training lakes, so any lineage carrying the holdout id is a violation.
//   2. Byte-level identity — every held-out crop's SHA-256 is compared against
//      every training crop (base) AND every augmented copy actually fed to the
//      model. Any pixel-identical match is a leaked copy.
// A near-duplicate grey-level metric is also reported for the drawer, but the
// pass/fail gate rests on the two deterministic checks above.

function cropHash(crop) {
  return crypto.createHash('sha256').update(Buffer.from(crop.buffer, crop.byteOffset, crop.byteLength)).digest('hex');
}

function masterFingerprint(master) {
  return crypto.createHash('sha256').update(Buffer.from(master.rgb.buffer, master.rgb.byteOffset, master.rgb.byteLength)).digest('hex');
}

function tileSignature(crop) {
  // 4x4 mean-pooled grayscale, scaled to 0..255
  const sig = new Float64Array(16);
  const cell = TILE / 4;
  for (let cy = 0; cy < 4; cy++) {
    for (let cx = 0; cx < 4; cx++) {
      let sum = 0;
      let count = 0;
      for (let y = cy * cell; y < (cy + 1) * cell; y++) {
        for (let x = cx * cell; x < (cx + 1) * cell; x++) {
          const i = (y * TILE + x) * 3;
          sum += 0.299 * crop[i] + 0.587 * crop[i + 1] + 0.114 * crop[i + 2];
          count++;
        }
      }
      sig[cy * 4 + cx] = sum / count;
    }
  }
  return sig;
}

function sigDistance(a, b) {
  let d = 0;
  for (let i = 0; i < 16; i++) d += Math.abs(a[i] - b[i]);
  return d / 16;
}

export function auditLeakage(masters, pool, holdoutId) {
  const holdout = masters[holdoutId];
  const holdoutTiles = holdout.tiles.map((t) => {
    const crop = cropFromMaster(holdout, t.x, t.y);
    return { gx: t.gx, gy: t.gy, sig: tileSignature(crop), hash: cropHash(crop) };
  });

  // -- structural lineage over every training sample (incl. augmented copies)
  let structuralViolations = 0;
  let trainingSamples = 0;
  for (const seat of pool.seats) {
    for (const item of seat.lineage) {
      trainingSamples++;
      if (item.lakeId !== seat.lakeId || pool.trainLakeIds.indexOf(item.lakeId) < 0 || item.lakeId === holdoutId) {
        structuralViolations++;
      }
    }
  }

  // -- collect hashes of everything that actually reaches the model
  const trainHashes = new Set();
  const trainBaseSigs = [];
  for (const seat of pool.seats) {
    const master = masters[seat.lakeId];
    for (const tile of master.tiles) {
      const crop = cropFromMaster(master, tile.x, tile.y);
      trainHashes.add(cropHash(crop));
      trainBaseSigs.push(tileSignature(crop));
    }
    // augmented copies: regenerate the exact crop the pool fed in and hash it
    for (const item of seat.lineage) {
      if (item.kind !== 'copy') continue;
      const src = cropFromMaster(master, item.x, item.y);
      const aug = transformTile(src, seedFrom('aug', pool.seed, item.lakeId, item.copy - 1));
      trainHashes.add(cropHash(aug));
    }
  }

  // -- byte-identity intersection
  let exactMatches = 0;
  const leakedCrops = [];
  for (const h of holdoutTiles) {
    if (trainHashes.has(h.hash)) {
      exactMatches++;
      leakedCrops.push({ gx: h.gx, gy: h.gy });
    }
  }

  // -- informational nearest-neighbour distance (not a gate)
  let minDistance = Infinity;
  let worst = null;
  for (const h of holdoutTiles) {
    let localMin = Infinity;
    for (const sig of trainBaseSigs) {
      const d = sigDistance(h.sig, sig);
      if (d < localMin) localMin = d;
    }
    if (localMin < minDistance) {
      minDistance = localMin;
      worst = { gx: h.gx, gy: h.gy };
    }
  }

  const holdoutFingerprint = masterFingerprint(holdout);
  const trainFingerprints = pool.trainLakeIds.map((id) => ({ lakeId: id, fingerprint: masterFingerprint(masters[id]) }));
  const siblingsIdentical = trainFingerprints.some((t) => t.fingerprint === holdoutFingerprint);

  const ok = structuralViolations === 0 && exactMatches === 0 && !siblingsIdentical;
  return {
    ok,
    holdoutId,
    holdoutName: LAKES.find((l) => l.id === holdoutId).name,
    trainLakeIds: pool.trainLakeIds.slice(),
    trainingSamples,
    trainingBaseCrops: trainBaseSigs.length,
    holdoutCrops: holdoutTiles.length,
    structuralViolations,
    exactMatches,
    leakedCrops,
    siblingMasterIdentical: siblingsIdentical,
    holdoutFingerprint: holdoutFingerprint.slice(0, 16),
    minSignatureDistance: Number.isFinite(minDistance) ? Number(minDistance.toFixed(3)) : null,
    worstHoldoutCrop: worst,
  };
}
