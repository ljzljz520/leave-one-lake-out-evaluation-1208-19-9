// Zero-dependency HTTP server for the benthic evaluation bench.
// Serves the static UI and the JSON/PNG endpoints the screen needs.

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { LAKES, CLASSES, TRAIN, SEATS, TIME_LIMIT_MS, SCORE_TOLERANCE, FEATURE_COUNT, FEATURE_NAMES, TILE, MASTER } from './src/constants.mjs';
import { buildMasters, buildTrainingPool, buildHoldoutSet, auditLeakage } from './src/dataset.mjs';
import { train, evaluate } from './src/trainer.mjs';
import { encodePng } from './src/png.mjs';

const ROOT = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.PORT || 4173);
const HOST = process.env.HOST || '127.0.0.1';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.svg': 'image/svg+xml',
  '.ico': 'image/x-icon',
};

console.log('[bench] building lake masters…');
const t0 = Date.now();
const masters = buildMasters({ log: (m) => console.log('  ' + m) });
console.log(`[bench] masters ready in ${Date.now() - t0}ms`);

// Per-holdout derived data is built lazily and cached in-process.
const poolCache = new Map();
const auditCache = new Map();
const holdoutCache = new Map();

function getPool(holdoutId) {
  if (!poolCache.has(holdoutId)) poolCache.set(holdoutId, buildTrainingPool(masters, holdoutId));
  return poolCache.get(holdoutId);
}
function getHoldout(holdoutId) {
  if (!holdoutCache.has(holdoutId)) holdoutCache.set(holdoutId, buildHoldoutSet(masters, holdoutId));
  return holdoutCache.get(holdoutId);
}
function getAudit(holdoutId) {
  if (!auditCache.has(holdoutId)) auditCache.set(holdoutId, auditLeakage(masters, getPool(holdoutId), holdoutId));
  return auditCache.get(holdoutId);
}

function json(res, status, body) {
  const data = JSON.stringify(body);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(data),
    'Cache-Control': 'no-store',
  });
  res.end(data);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    let data = '';
    req.on('data', (chunk) => {
      data += chunk;
      if (data.length > 1e6) reject(new Error('body too large'));
    });
    req.on('end', () => {
      try {
        resolve(data ? JSON.parse(data) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

function serveStatic(req, res, pathname) {
  // Everything except the API is served from /public.
  const rel = pathname === '/' ? '/index.html' : pathname;
  const filePath = path.normalize(path.join(ROOT, 'public', rel));
  if (!filePath.startsWith(path.join(ROOT, 'public'))) {
    res.writeHead(403);
    res.end('forbidden');
    return;
  }
  fs.readFile(filePath, (err, buf) => {
    if (err) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('not found');
      return;
    }
    res.writeHead(200, {
      'Content-Type': MIME[path.extname(filePath)] || 'application/octet-stream',
      'Cache-Control': 'no-cache',
    });
    res.end(buf);
  });
}

function classFeatureMeans(holdout) {
  // per-class mean of the raw (un-standardised) feature vector; used to show a
  // tile's descriptor against its class centroid in the provenance drawer.
  const sums = CLASSES.map(() => new Array(FEATURE_COUNT).fill(0));
  const counts = new Array(CLASSES.length).fill(0);
  for (const t of holdout.tiles) {
    counts[t.label]++;
    for (let k = 0; k < FEATURE_COUNT; k++) sums[t.label][k] += t.feat[k];
  }
  return sums.map((row, c) =>
    row.map((v) => (counts[c] ? Number((v / counts[c]).toFixed(5)) : 0)),
  );
}

function lakeMeta() {  return LAKES.map((l) => ({
    id: l.id,
    name: l.name,
    en: l.en,
    region: l.region,
    reading: l.reading,
    holdoutByDefault: l.holdoutByDefault,
  }));
}

async function handleApi(req, res, url) {
  const { pathname } = url;

  if (pathname === '/api/config') {
    json(res, 200, {
      lakes: lakeMeta(),
      classes: CLASSES,
      train: TRAIN,
      seats: SEATS,
      timeLimitMs: TIME_LIMIT_MS,
      scoreTolerance: SCORE_TOLERANCE,
      featureCount: FEATURE_COUNT,
      tileSize: TILE,
      masterSize: MASTER,
    });
    return true;
  }

  if (pathname === '/api/lake.png') {
    const id = url.searchParams.get('id');
    const master = masters[id];
    if (!master) {
      json(res, 404, { error: 'unknown lake' });
      return true;
    }
    const png = encodePng(master.rgb, master.width, master.height);
    res.writeHead(200, { 'Content-Type': 'image/png', 'Content-Length': png.length, 'Cache-Control': 'max-age=86400' });
    res.end(png);
    return true;
  }

  if (pathname === '/api/holdout') {
    const id = url.searchParams.get('id');
    if (!masters[id]) {
      json(res, 404, { error: 'unknown lake' });
      return true;
    }
    const holdout = getHoldout(id);
    const audit = getAudit(id);
    const pool = getPool(id);
    json(res, 200, {
      holdoutId: id,
      featureNames: FEATURE_NAMES,
      tiles: holdout.tiles.map((t, i) => ({
        index: i,
        gx: t.gx,
        gy: t.gy,
        x: t.x,
        y: t.y,
        trueLabel: t.label,
        counts: t.counts,
        feat: Array.from(t.feat, (v) => Number(v.toFixed(5))),
      })),
      classFeatMean: classFeatureMeans(holdout),
      audit,
      trainSeats: pool.seats.map((s) => ({ seat: s.seat, lakeId: s.lakeId, lakeName: s.lakeName, n: s.n })),
      trainLakeIds: pool.trainLakeIds,
    });
    return true;
  }

  if (pathname === '/api/audit') {
    const id = url.searchParams.get('id');
    if (!masters[id]) {
      json(res, 404, { error: 'unknown lake' });
      return true;
    }
    json(res, 200, getAudit(id));
    return true;
  }

  if (pathname === '/api/train' && req.method === 'POST') {
    const body = await readBody(req);
    const mode = body.mode === 'parallel' ? 'parallel' : 'centralized';
    const holdoutId = body.holdoutId;
    if (!masters[holdoutId]) {
      json(res, 400, { error: 'unknown holdout lake' });
      return true;
    }
    const pool = getPool(holdoutId);
    const holdout = getHoldout(holdoutId);
    const audit = getAudit(holdoutId);
    if (!audit.ok) {
      json(res, 409, { error: 'holdout leakage audit failed; refusing to train', audit });
      return true;
    }

    // Server-Sent progress stream (chunked NDJSON is simpler over POST).
    res.writeHead(200, {
      'Content-Type': 'application/x-ndjson; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Accel-Buffering': 'no',
    });
    const emit = (obj) => res.write(JSON.stringify(obj) + '\n');

    emit({ type: 'start', mode, holdoutId, audit });
    const result = await train({
      pool,
      mode,
      onProgress: (p) => emit({ type: 'epoch', mode, ...p }),
    });
    const evaluation = await evaluate({ holdout, weights: result.weights, layout: result.layout, norm: pool.norm });
    emit({
      type: 'done',
      mode,
      holdoutId,
      elapsedMs: result.elapsedMs,
      steps: result.steps,
      withinLimit: result.elapsedMs <= TIME_LIMIT_MS,
      correct: evaluation.correct,
      total: evaluation.total,
      accuracy: evaluation.accuracy,
      meanScore: evaluation.meanScore,
      confusion: evaluation.confusion,
      predictions: evaluation.predictions,
      weightHash: hashWeights(result.weights),
    });
    res.end();
    return true;
  }

  return false;
}

function hashWeights(w) {
  // cheap stable digest for the bit-identical check
  const buf = Buffer.from(w.buffer, w.byteOffset, w.byteLength);
  let h1 = 0x811c9dc5 >>> 0;
  for (let i = 0; i < buf.length; i++) {
    h1 ^= buf[i];
    h1 = Math.imul(h1, 16777619) >>> 0;
  }
  return h1.toString(16).padStart(8, '0');
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${req.headers.host || 'localhost'}`);
    if (url.pathname.startsWith('/api/')) {
      const handled = await handleApi(req, res, url);
      if (!handled) json(res, 404, { error: 'unknown endpoint' });
      return;
    }
    serveStatic(req, res, url.pathname);
  } catch (err) {
    console.error('[bench] request error', err);
    if (!res.headersSent) json(res, 500, { error: String(err && err.message ? err.message : err) });
    else res.end();
  }
});

server.listen(PORT, HOST, () => {
  console.log(`[bench] http://${HOST}:${PORT}`);
});
