// Shared configuration for the leave-one-lake-out benthic evaluation bench.

export const MASTER = 720; // master lake image side, pixels
export const TILE = 24; // crop side, pixels
export const STRIDE = 24; // crop stride (non-overlapping)
export const GRID = 30; // 30 x 24 = 720
export const EDGE = 0;
export const CLASS_COUNT = 4;
export const TILE_PIXELS = TILE * TILE;

// Benthic substrate classes. Colours are the un-tinted palette; each lake's
// sensor signature tints and textures them, so the same class looks different
// in every lake. That is what makes leave-one-lake-out non-trivial.
export const CLASSES = [
  { id: 'sand', name: '砂质', en: 'Sand', base: [212, 195, 149] },
  { id: 'mud', name: '泥质', en: 'Mud', base: [92, 79, 62] },
  { id: 'gravel', name: '砾石', en: 'Gravel', base: [158, 154, 142] },
  { id: 'rock', name: '基岩', en: 'Rock', base: [104, 110, 116] },
];

// Five built-in lakes. Each has a palette multiplier, sensor signature and a
// short reading used by the provenance drawer. `holdout` is the default lake
// reserved for validation on first load.
export const LAKES = [
  {
    id: 'qinghai',
    name: '青海湖',
    en: 'Qinghai Lake',
    region: '高原咸水湖 · 3200 m',
    holdoutByDefault: true,
    tint: [0.74, 0.86, 0.95],
    gain: 0.82,
    turbidity: 0.35,
    caustic: 6,
    vignette: 0.28,
    grain: 3.2,
    ripple: 0.9,
    snow: 14,
    mix: [0.35, 0.0, 0.15, 0.3],
    reading:
      '高寒矿化水，湖底以砂质与基岩为主，冷水使画面整体偏青蓝。若把它裁进训练集，模型会记住湖水的青色调而不是底质纹理，留出验证就失去意义。',
  },
  {
    id: 'dongting',
    name: '洞庭湖',
    en: 'Dongting Lake',
    region: '长江泛滥平原 · 通江湖泊',
    holdoutByDefault: false,
    tint: [0.98, 0.92, 0.70],
    gain: 0.9,
    turbidity: 0.45,
    caustic: 1,
    vignette: 0.2,
    grain: 4.2,
    ripple: 0.55,
    snow: 0,
    mix: [0.2, 0.42, 0.2, 0.0],
    reading:
      '含沙量高，水体浑浊发黄，泥质与砂质交错。浊度把砾石细节磨平，是最容易与其它湖混淆的一座。',
  },
  {
    id: 'taihu',
    name: '太湖',
    en: 'Taihu Lake',
    region: '浅水富营养化 · 藻华频发',
    holdoutByDefault: false,
    tint: [0.86, 0.97, 0.72],
    gain: 0.95,
    turbidity: 0.55,
    caustic: 2,
    vignette: 0.16,
    grain: 4.8,
    ripple: 0.5,
    snow: 0,
    mix: [0.05, 0.45, 0.3, 0.0],
    reading:
      '浅水藻型湖，底质多泥与砾石，绿色调来自藻类。纹理被藻膜覆盖，与洞庭湖一样偏软。',
  },
  {
    id: 'lugu',
    name: '泸沽湖',
    en: 'Lugu Lake',
    region: '高原深水 · 透明度 11 m',
    holdoutByDefault: false,
    tint: [0.72, 0.94, 0.94],
    gain: 1.0,
    turbidity: 0.08,
    caustic: 11,
    vignette: 0.3,
    grain: 2.4,
    ripple: 1.35,
    snow: 18,
    mix: [0.4, 0.0, 0.12, 0.3],
    reading:
      '能见度极高，水下光斑强烈，砂质与基岩清晰可辨。透明度高反而让 caustics 成为一类干扰特征。',
  },
  {
    id: 'jingpo',
    name: '镜泊湖',
    en: 'Jingpo Lake',
    region: '火山堰塞湖 · 玄武岩底',
    holdoutByDefault: false,
    tint: [0.78, 0.84, 0.90],
    gain: 0.72,
    turbidity: 0.28,
    caustic: 3,
    vignette: 0.34,
    grain: 3.6,
    ripple: 0.7,
    snow: 0,
    mix: [0.1, 0.05, 0.25, 0.45],
    reading:
      '玄武岩底质，整体偏冷偏暗，基岩占比最高。低照度让砾石与基岩的区分变难。',
  },
];

export const TRAIN = {
  epochs: 20,
  batchSize: 80,
  lr: 0.1,
  momentum: 0.85,
  l2: 3e-5,
  hidden: 32,
  copiesPerTrainLake: 500, // augmented crop copies built on top of each lake's 900 tiles
  seed: 20251212,
};

export const SEATS = 4;
export const TIME_LIMIT_MS = 15000;
export const SCORE_TOLERANCE = 0.0005;

// Feature vector layout (17 dims). Names double as tooltips in the drawer.
// Texture-dominant and tint/gain-invariant by design: a lake's sensor signature
// shifts colour and exposure, not roughness statistics, so these descriptors
// survive leave-one-lake-out instead of memorising the held-out lake's tint.
export const FEATURE_NAMES = [
  '亮度离散系数 σ/μ',
  '梯度粗糙度',
  '梯度离散系数',
  '强边缘占比',
  '归一化高频能量',
  '高频方差占比',
  'R-G 相关',
  'G-B 相关',
  '亮度偏度',
  '亮度峰度',
  '水平自相关',
  '垂直自相关',
  '拉普拉斯能量',
  '左上相对亮度',
  '右上相对亮度',
  '左下相对亮度',
  '右下相对亮度',
];

export const FEATURE_COUNT = FEATURE_NAMES.length;
