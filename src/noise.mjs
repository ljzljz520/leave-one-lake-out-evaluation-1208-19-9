// Integer-hash based value noise and Worley (cellular) noise. All functions are
// pure and deterministic for a given seed, so the five lake masters are rebuilt
// identically on every boot.

export function hash2i(x, y, seed) {
  let h = (seed ^ Math.imul(x | 0, 374761393) ^ Math.imul(y | 0, 668265263)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return (h ^ (h >>> 16)) >>> 0;
}

export function rand01(x, y, seed) {
  return hash2i(x, y, seed) / 4294967296;
}

function smooth(t) {
  return t * t * (3 - 2 * t);
}

export function valueNoise(x, y, seed) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = smooth(x - ix);
  const fy = smooth(y - iy);
  const v00 = rand01(ix, iy, seed);
  const v10 = rand01(ix + 1, iy, seed);
  const v01 = rand01(ix, iy + 1, seed);
  const v11 = rand01(ix + 1, iy + 1, seed);
  const a = v00 + (v10 - v00) * fx;
  const b = v01 + (v11 - v01) * fx;
  return a + (b - a) * fy;
}

export function fbm(x, y, seed, octaves = 3, lacunarity = 2, gain = 0.5) {
  let sum = 0;
  let amp = 1;
  let norm = 0;
  let fx = x;
  let fy = y;
  for (let o = 0; o < octaves; o++) {
    sum += valueNoise(fx, fy, seed + o * 131) * amp;
    norm += amp;
    amp *= gain;
    fx *= lacunarity;
    fy *= lacunarity;
  }
  return sum / norm;
}

// Worley noise. Writes f1/f2 (nearest and second-nearest distances) and the
// nearest cell's hash into out[] to avoid per-pixel allocation.
export function worley(x, y, cell, seed, out) {
  const gx = Math.floor(x / cell);
  const gy = Math.floor(y / cell);
  let f1 = 1e9;
  let f2 = 1e9;
  let id = 0;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const cx = gx + dx;
      const cy = gy + dy;
      const px = (cx + rand01(cx, cy, seed)) * cell;
      const py = (cy + rand01(cx, cy, seed ^ 0x9e3779b9)) * cell;
      const ddx = px - x;
      const ddy = py - y;
      const d = Math.sqrt(ddx * ddx + ddy * ddy);
      if (d < f1) {
        f2 = f1;
        f1 = d;
        id = hash2i(cx, cy, seed);
      } else if (d < f2) {
        f2 = d;
      }
    }
  }
  out[0] = f1;
  out[1] = f2;
  out[2] = id;
}
