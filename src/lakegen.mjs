// Procedural lake-master generation. Each lake is a 744x744 RGB master rendered
// from a substrate field plus that lake's water/sensor signature. The substrate
// class map is kept alongside the pixels so tile labels are derived from the
// majority class, never hand-assigned.

import { MASTER, CLASSES, LAKES } from './constants.mjs';
import { mulberry32, seedFrom, shuffleInPlace, clamp8 } from './rng.mjs';
import { fbm, valueNoise, worley, rand01 } from './noise.mjs';

const SITE_CELLS = 6;
const SITE_SIZE = MASTER / SITE_CELLS; // 124 px

function buildSites(lake, rand) {
  const target = new Array(CLASSES.length).fill(0);
  let assigned = 0;
  // floor by proportions, then guarantee a visible patch of every class
  for (let c = 0; c < CLASSES.length; c++) {
    target[c] = Math.max(3, Math.round(lake.mix[c] * SITE_CELLS * SITE_CELLS));
    assigned += target[c];
  }
  while (assigned > SITE_CELLS * SITE_CELLS) {
    const c = target.indexOf(Math.max(...target));
    target[c] -= 1;
    assigned -= 1;
  }
  while (assigned < SITE_CELLS * SITE_CELLS) {
    const c = target.indexOf(Math.min(...target));
    target[c] += 1;
    assigned += 1;
  }
  const bag = [];
  for (let c = 0; c < CLASSES.length; c++) for (let i = 0; i < target[c]; i++) bag.push(c);
  shuffleInPlace(bag, rand);

  const sites = new Array(SITE_CELLS * SITE_CELLS);
  let k = 0;
  for (let sy = 0; sy < SITE_CELLS; sy++) {
    for (let sx = 0; sx < SITE_CELLS; sx++) {
      sites[sy * SITE_CELLS + sx] = {
        cx: (sx + 0.15 + rand() * 0.7) * SITE_SIZE,
        cy: (sy + 0.15 + rand() * 0.7) * SITE_SIZE,
        cls: bag[k++],
      };
    }
  }
  return sites;
}

function nearestSiteClass(sites, wx, wy) {
  const gx = Math.min(SITE_CELLS - 1, Math.max(0, Math.floor(wx / SITE_SIZE)));
  const gy = Math.min(SITE_CELLS - 1, Math.max(0, Math.floor(wy / SITE_SIZE)));
  let best = 1e18;
  let cls = 0;
  for (let dy = -1; dy <= 1; dy++) {
    for (let dx = -1; dx <= 1; dx++) {
      const sx = Math.min(SITE_CELLS - 1, Math.max(0, gx + dx));
      const sy = Math.min(SITE_CELLS - 1, Math.max(0, gy + dy));
      const s = sites[sy * SITE_CELLS + sx];
      const ddx = s.cx - wx;
      const ddy = s.cy - wy;
      const d = ddx * ddx + ddy * ddy;
      if (d < best) {
        best = d;
        cls = s.cls;
      }
    }
  }
  return cls;
}

const wr = new Float64Array(3);
const wr2 = new Float64Array(3);

export function generateLake(lake) {
  const rand = mulberry32(seedFrom('lake-sites', lake.id));
  const sites = buildSites(lake, rand);
  const seedWarp = seedFrom('warp', lake.id);
  const seedMottle = seedFrom('mottle', lake.id);
  const seedFine = seedFrom('fine', lake.id);
  const seedPebble = seedFrom('pebble', lake.id);
  const seedCrack = seedFrom('crack', lake.id);
  const seedCaustic = seedFrom('caustic', lake.id);
  const seedGrain = seedFrom('grain', lake.id);
  const seedSparkle = seedFrom('sparkle', lake.id);
  const seedWater = seedFrom('water', lake.id);

  const rgb = new Uint8ClampedArray(MASTER * MASTER * 3);
  const classMap = new Uint8Array(MASTER * MASTER);
  const turb = lake.turbidity;
  const cx = MASTER / 2;
  const cy = MASTER / 2;
  const maxD = Math.hypot(cx, cy);
  const [tr, tg, tb] = lake.tint;
  const waterR = 40 * tr + 20;
  const waterG = 70 * tg + 20;
  const waterB = 85 * tb + 20;
  const causticK = lake.caustic;

  for (let y = 0; y < MASTER; y++) {
    for (let x = 0; x < MASTER; x++) {
      const wx = x + (fbm(x / 90, y / 90, seedWarp, 3) - 0.5) * 58;
      const wy = y + (fbm(x / 90 + 40, y / 90, seedWarp ^ 0x5bd1e995, 3) - 0.5) * 58;
      const cls = nearestSiteClass(sites, wx, wy);
      classMap[y * MASTER + x] = cls;

      const mottle = fbm(x / 34, y / 34, seedMottle, 3);
      const fine = valueNoise(x / 1.7, y / 1.7, seedFine);
      const base = CLASSES[cls].base;
      let r;
      let g;
      let b;

      if (cls === 0) {
        // sand: fine even grain, gentle mottling
        const shade = 0.88 + 0.22 * mottle + 0.06 * (fine - 0.5);
        r = base[0] * shade + fine * 9;
        g = base[1] * shade + fine * 8;
        b = base[2] * shade + fine * 7;
        if (rand01(x, y, seedSparkle) > 0.988) {
          r += 22;
          g += 21;
          b += 18;
        }
      } else if (cls === 1) {
        // mud: soft dark swirls, little high-frequency detail
        const shade = 0.78 + 0.34 * mottle;
        r = base[0] * shade + fine * 4;
        g = base[1] * shade + fine * 4;
        b = base[2] * shade + fine * 3;
      } else if (cls === 2) {
        // gravel: packed pebbles, bright crowns and dark crevices
        worley(x, y, 5.2, seedPebble, wr);
        const pebble = Math.max(0, 1 - wr[0] / 4.4);
        const crevice = wr[1] - wr[0] < 0.85 ? 0.62 : 1;
        const jitter = ((wr[2] >>> 8) % 21) - 10;
        const shade = (0.58 + 0.5 * pebble) * crevice;
        r = base[0] * shade + jitter + fine * 6;
        g = base[1] * shade + jitter + fine * 6;
        b = base[2] * shade + jitter + fine * 5;
      } else {
        // rock: cracked slabs with light veins
        const crack = fbm(x / 9, y / 9, seedCrack, 4);
        const ridge = 1 - Math.abs(2 * crack - 1);
        const vein = ridge > 0.9 ? 1.14 : 1;
        const shade = (0.62 + 0.44 * (0.6 * mottle + 0.4 * ridge)) * vein;
        r = base[0] * shade + fine * 5;
        g = base[1] * shade + fine * 5;
        b = base[2] * shade + fine * 5;
      }

      // ---- lake sensor signature ----
      const waterVar = 0.75 + 0.5 * fbm(x / 60, y / 60, seedWater, 2);
      const haze = turb * 0.42 * waterVar;
      r = r * (1 - haze) + waterR * haze;
      g = g * (1 - haze) + waterG * haze;
      b = b * (1 - haze) + waterB * haze;

      if (causticK > 0) {
        const cn = valueNoise(x / 6.5, y / 6.5, seedCaustic);
        const streak = Math.pow(cn, 5) * causticK * 2.6;
        r += streak * (0.8 + 0.2 * tr);
        g += streak * (0.85 + 0.15 * tg);
        b += streak;
      }

      r = r * tr * lake.gain;
      g = g * tg * lake.gain;
      b = b * tb * lake.gain;

      const d = Math.hypot(x - cx, y - cy) / maxD;
      const vig = 1 - lake.vignette * d * d;
      r *= vig;
      g *= vig;
      b *= vig;

      if (lake.snow > 0 && rand01(x, y, seedSparkle ^ 0x27d4eb2d) > 0.9994) {
        const s = (lake.snow / 18) * 55;
        r += s;
        g += s;
        b += s * 0.9;
      }

      const grain = (rand01(x, y, seedGrain) - 0.5) * lake.grain;
      const o = (y * MASTER + x) * 3;
      rgb[o] = clamp8(r + grain);
      rgb[o + 1] = clamp8(g + grain);
      rgb[o + 2] = clamp8(b + grain);
    }
  }

  blurInPlace(rgb, MASTER, turb > 0.6 ? 1 : 0);
  return { rgb, classMap, width: MASTER, height: MASTER };
}

function blurInPlace(rgb, size, radius) {
  if (radius <= 0) return;
  const tmp = new Uint8ClampedArray(rgb.length);
  const w = radius * 2 + 1;
  // horizontal
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      let n = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = Math.min(size - 1, Math.max(0, x + k));
        const o = (y * size + xx) * 3;
        sr += rgb[o];
        sg += rgb[o + 1];
        sb += rgb[o + 2];
        n++;
      }
      const o = (y * size + x) * 3;
      tmp[o] = sr / w;
      tmp[o + 1] = sg / w;
      tmp[o + 2] = sb / w;
    }
  }
  // vertical
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let sr = 0;
      let sg = 0;
      let sb = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = Math.min(size - 1, Math.max(0, y + k));
        const o = (yy * size + x) * 3;
        sr += tmp[o];
        sg += tmp[o + 1];
        sb += tmp[o + 2];
      }
      const o = (y * size + x) * 3;
      rgb[o] = sr / w;
      rgb[o + 1] = sg / w;
      rgb[o + 2] = sb / w;
    }
  }
}

export function lakeById(id) {
  return LAKES.find((l) => l.id === id) || null;
}
