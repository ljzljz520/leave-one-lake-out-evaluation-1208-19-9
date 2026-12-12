// Front-end controller for the benthic evaluation bench.
// Zero dependencies: plain DOM + Canvas.

const state = {
  config: null,
  holdoutId: null,
  holdout: null, // { tiles, audit, trainSeats }
  mode: 'centralized',
  view: 'truth',
  runs: {}, // mode -> result payload
  selected: -1,
  lakeImage: null, // HTMLImageElement for the holdout master
  busy: false,
};

const $ = (sel) => document.querySelector(sel);
const CLASS_COLORS = [
  'rgb(214,197,149)', // sand
  'rgb(150,120,88)', // mud
  'rgb(178,176,166)', // gravel
  'rgb(120,132,142)', // rock
];
const CLASS_NAMES = ['砂质', '泥质', '砾石', '基岩'];
const CLASS_EN = ['Sand', 'Mud', 'Gravel', 'Rock'];
// distinct translucent overlays for the prediction/false-colour views
const CLASS_OVERLAY = [
  'rgba(226,205,120,0.82)',
  'rgba(196,140,86,0.82)',
  'rgba(120,205,168,0.82)',
  'rgba(110,150,220,0.82)',
];

const canvas = $('#map');
const ctx = canvas.getContext('2d');
const GRID = 30;
const CELL = canvas.width / GRID;

// ---------------------------------------------------------------------------
// boot
// ---------------------------------------------------------------------------

async function boot() {
  const config = await fetchJson('/api/config');
  state.config = config;
  const defaultLake = config.lakes.find((l) => l.holdoutByDefault) || config.lakes[0];
  renderLakeList(config.lakes, defaultLake.id);
  wireModeSwitch();
  wireViewSwitch();
  wireCanvas();
  wireRun();
  await selectLake(defaultLake.id);
}

async function fetchJson(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} -> ${res.status}`);
  return res.json();
}

function renderLakeList(lakes, activeId) {
  const list = $('#lake-list');
  list.innerHTML = '';
  for (const lake of lakes) {
    const btn = document.createElement('button');
    btn.className = 'lake';
    btn.type = 'button';
    btn.setAttribute('aria-pressed', String(lake.id === activeId));
    btn.dataset.lakeId = lake.id;
    btn.innerHTML = `
      <div class="lake-thumb" style="background-image:url('/api/lake.png?id=${lake.id}')"></div>
      <div class="lake-meta">
        <div class="lake-name">${lake.name}${lake.id === activeId ? '<span class="tag">验证湖</span>' : ''}</div>
        <div class="lake-region">${lake.region}</div>
      </div>`;
    btn.addEventListener('click', () => selectLake(lake.id));
    list.appendChild(btn);
  }
}

async function selectLake(id) {
  if (state.busy) return;
  state.holdoutId = id;
  state.runs = {};
  state.selected = -1;
  state.view = 'truth';
  document.querySelectorAll('.lake').forEach((el) => {
    const on = el.dataset.lakeId === id;
    el.setAttribute('aria-pressed', String(on));
    const nameEl = el.querySelector('.lake-name');
    const base = state.config.lakes.find((l) => l.id === el.dataset.lakeId).name;
    nameEl.innerHTML = `${base}${on ? '<span class="tag">验证湖</span>' : ''}`;
  });
  updateViewButtons();
  resetCompare();
  clearDrawer();
  hoverTip(null);

  const [holdout, img] = await Promise.all([
    fetchJson(`/api/holdout?id=${id}`),
    loadImage(`/api/lake.png?id=${id}`),
  ]);
  state.holdout = holdout;
  state.lakeImage = img;

  const lake = state.config.lakes.find((l) => l.id === id);
  $('#stage-title').textContent = `${lake.name} · ${lake.en}`;
  $('#stage-sub').textContent = `整湖留出验证 · 训练集为另外 4 座湖 · ${holdout.tiles.length} 格`;

  renderAudit(holdout.audit);
  renderSummaryPlaceholder();
  draw();
}

// ---------------------------------------------------------------------------
// audit / red line
// ---------------------------------------------------------------------------

function renderAudit(audit) {
  const redline = $('#redline');
  redline.dataset.state = audit.ok ? 'pass' : 'fail';
  $('#redline-text').textContent = audit.ok ? '留出湖 0 泄漏' : '检测到泄漏';
  const verdict = $('#audit-verdict');
  verdict.textContent = audit.ok ? '通过' : '未通过';
  verdict.className = audit.ok ? 'hint ok' : 'hint bad';

  const rows = [
    ['留出湖', audit.holdoutName, null],
    ['训练湖', audit.trainLakeIds.map((id) => lakeName(id)).join(' · '), null],
    ['训练样本', audit.trainingSamples.toLocaleString('zh-CN'), null],
    ['结构血缘违规', audit.structuralViolations, audit.structuralViolations === 0],
    ['像素级重复裁切', audit.exactMatches, audit.exactMatches === 0],
    ['同源母图', audit.siblingMasterIdentical ? '是' : '否', !audit.siblingMasterIdentical],
    ['母图指纹', audit.holdoutFingerprint, null],
  ];
  const dl = $('#audit-stats');
  dl.innerHTML = rows
    .map(([k, v, ok]) => {
      const cls = ok === null ? '' : ok ? 'ok' : 'bad';
      return `<dt>${k}</dt><dd class="${cls}">${v}</dd>`;
    })
    .join('');
  $('#audit-note').textContent =
    '审计在构建训练池时按结构血缘逐样本校验，并对留出湖全部裁切与训练池（含增强副本）做 SHA-256 逐像素比对；两项均为零才允许训练。';
}

function lakeName(id) {
  const l = state.config.lakes.find((x) => x.id === id);
  return l ? l.name : id;
}

// ---------------------------------------------------------------------------
// mode / view switches
// ---------------------------------------------------------------------------

function wireModeSwitch() {
  document.querySelectorAll('.mode').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (state.busy) return;
      state.mode = btn.dataset.mode;
      document.querySelectorAll('.mode').forEach((b) => {
        b.setAttribute('aria-selected', String(b.dataset.mode === state.mode));
      });
    });
  });
}

function wireViewSwitch() {
  document.querySelectorAll('#view-switch .chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.disabled) return;
      state.view = btn.dataset.view;
      updateViewButtons();
      draw();
      renderSummary();
    });
  });
}

function updateViewButtons() {
  document.querySelectorAll('#view-switch .chip').forEach((btn) => {
    const v = btn.dataset.view;
    btn.classList.toggle('active', v === state.view);
    if (v === 'truth') return;
    btn.disabled = !state.runs[v];
  });
}

// ---------------------------------------------------------------------------
// training
// ---------------------------------------------------------------------------

function wireRun() {
  $('#run').addEventListener('click', runTraining);
}

async function runTraining() {
  if (state.busy) return;
  const audit = state.holdout.audit;
  if (!audit.ok) {
    alert('留湖泄漏审计未通过，已拒绝训练。');
    return;
  }
  state.busy = true;
  const runBtn = $('#run');
  runBtn.disabled = true;
  runBtn.textContent = '训练中…';
  const progress = $('#progress');
  progress.hidden = false;
  setProgress(0, '准备数据…', '');

  const mode = state.mode;
  const started = performance.now();
  try {
    const res = await fetch('/api/train', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, holdoutId: state.holdoutId }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.error || `训练失败 (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (!line) continue;
        handleEvent(JSON.parse(line), started);
      }
    }
  } catch (err) {
    setProgress(0, `失败：${err.message}`, '', true);
  } finally {
    state.busy = false;
    runBtn.disabled = false;
    runBtn.textContent = '开始训练并评测';
  }
}

function handleEvent(evt, started) {
  if (evt.type === 'epoch') {
    const pct = Math.round((evt.epoch / evt.epochs) * 100);
    setProgress(
      pct,
      `第 ${evt.epoch}/${evt.epochs} 轮`,
      `${evt.steps} 步 · ${(evt.elapsedMs / 1000).toFixed(2)}s`,
    );
  } else if (evt.type === 'done') {
    state.runs[evt.mode] = evt;
    setProgress(100, '完成', `${(evt.elapsedMs / 1000).toFixed(2)}s`);
    state.view = evt.mode;
    updateViewButtons();
    renderSummary();
    updateCompare();
    draw();
  }
}

function setProgress(pct, label, step, error = false) {
  $('#bar-fill').style.width = `${pct}%`;
  $('#progress-label').textContent = label;
  $('#progress-step').textContent = step;
  $('#bar-fill').style.background = error
    ? 'linear-gradient(90deg,#e27a7a,#b95a5a)'
    : 'linear-gradient(90deg, var(--accent), var(--accent-2))';
}

// ---------------------------------------------------------------------------
// map drawing
// ---------------------------------------------------------------------------

function tileColor(label) {
  return CLASS_COLORS[label];
}

function draw() {
  if (!state.holdout) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // base lake image
  if (state.lakeImage) {
    ctx.drawImage(state.lakeImage, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.fillStyle = '#0a1016';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  const run = state.view === 'truth' ? null : state.runs[state.view];
  const showTruth = state.view === 'truth';

  for (const tile of state.holdout.tiles) {
    const x = tile.gx * CELL;
    const y = tile.gy * CELL;

    if (showTruth) {
      // faint tint marking the true substrate so the grid reads at a glance
      ctx.fillStyle = withAlpha(tileColor(tile.trueLabel), 0.16);
      ctx.fillRect(x, y, CELL, CELL);
    } else if (run) {
      const p = run.predictions[tile.index];
      const colour = CLASS_OVERLAY[p.predLabel];
      ctx.fillStyle = colour;
      ctx.fillRect(x, y, CELL, CELL);
      if (!p.correct) {
        // wrong predictions get a strong diagonal-hatched border, not colour alone
        drawWrongMark(x, y, CELL);
      } else {
        ctx.strokeStyle = 'rgba(255,255,255,0.06)';
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, CELL - 1, CELL - 1);
      }
    }
  }

  // grid lines always on top
  ctx.strokeStyle = showTruth ? 'rgba(255,255,255,0.10)' : 'rgba(6,12,16,0.35)';
  ctx.lineWidth = 1;
  for (let i = 0; i <= GRID; i++) {
    const p = Math.round(i * CELL) + 0.5;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, canvas.height);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, p);
    ctx.lineTo(canvas.width, p);
    ctx.stroke();
  }

  // selection
  if (state.selected >= 0) {
    const t = state.holdout.tiles[state.selected];
    const x = t.gx * CELL;
    const y = t.gy * CELL;
    ctx.save();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2.5;
    ctx.shadowColor = 'rgba(0,0,0,0.8)';
    ctx.shadowBlur = 6;
    ctx.strokeRect(x + 1.5, y + 1.5, CELL - 3, CELL - 3);
    ctx.restore();
  }
}

function drawWrongMark(x, y, size) {
  ctx.save();
  // clip strictly to this cell so the hatch cannot bleed into neighbours
  ctx.beginPath();
  ctx.rect(x, y, size, size);
  ctx.clip();
  // dark hatch on top of the coloured fill
  ctx.strokeStyle = 'rgba(10, 14, 18, 0.55)';
  ctx.lineWidth = 2;
  for (let d = -size; d < size * 2; d += 6) {
    ctx.beginPath();
    ctx.moveTo(x + d, y);
    ctx.lineTo(x + d - size, y + size);
    ctx.stroke();
  }
  // crisp border marks the wrong cell even when zoomed out
  ctx.strokeStyle = 'rgba(255,255,255,0.9)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x + 0.75, y + 0.75, size - 1.5, size - 1.5);
  ctx.restore();
}

function withAlpha(rgb, a) {
  return rgb.replace('rgb(', 'rgba(').replace(')', `,${a})`);
}

function wireCanvas() {
  canvas.addEventListener('click', (e) => {
    if (!state.holdout) return;
    const rect = canvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const py = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const gx = Math.floor(px / CELL);
    const gy = Math.floor(py / CELL);
    if (gx < 0 || gy < 0 || gx >= GRID || gy >= GRID) return;
    const idx = gy * GRID + gx;
    selectTile(idx);
  });

  canvas.addEventListener('mousemove', (e) => {
    if (!state.holdout) return;
    const rect = canvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const py = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const gx = Math.floor(px / CELL);
    const gy = Math.floor(py / CELL);
    if (gx < 0 || gy < 0 || gx >= GRID || gy >= GRID) return hoverTip(null);
    const idx = gy * GRID + gx;
    const t = state.holdout.tiles[idx];
    const run = state.view === 'truth' ? null : state.runs[state.view];
    let text = `(${t.gx}, ${t.gy}) 真值 ${CLASS_NAMES[t.trueLabel]}`;
    if (run) {
      const p = run.predictions[idx];
      text += ` · 预测 ${CLASS_NAMES[p.predLabel]} ${(p.score * 100).toFixed(0)}%`;
    }
    hoverTip(text, e.clientX - rect.left, e.clientY - rect.top);
  });

  canvas.addEventListener('mouseleave', () => hoverTip(null));
}

function hoverTip(text, x, y) {
  const tip = $('#hover-tip');
  if (text === null) {
    tip.hidden = true;
    return;
  }
  tip.hidden = false;
  tip.textContent = text;
  tip.style.left = `${Math.min(x, canvas.clientWidth - 20)}px`;
  tip.style.top = `${Math.min(y, canvas.clientHeight - 20)}px`;
}

// ---------------------------------------------------------------------------
// provenance drawer
// ---------------------------------------------------------------------------

function clearDrawer() {
  $('#drawer-empty').hidden = false;
  $('#drawer-body').hidden = true;
  $('#drawer-body').innerHTML = '';
}

function selectTile(idx) {
  state.selected = idx;
  draw();
  renderDrawer(idx);
}

function renderDrawer(idx) {
  const t = state.holdout.tiles[idx];
  const run = state.view === 'truth' ? null : state.runs[state.view];
  const lake = state.config.lakes.find((l) => l.id === state.holdoutId);
  const tileMatched = state.holdout.audit.exactMatches === 0;

  $('#drawer-empty').hidden = true;
  const body = $('#drawer-body');
  body.hidden = false;

  const samples = t.load
    ? ''
    : '';
  const trueName = CLASS_NAMES[t.trueLabel];

  let verdictHtml = '';
  let probsHtml = '';
  let featHtml = '';
  if (run) {
    const p = run.predictions[idx];
    const cls = p.correct ? 'ok' : 'bad';
    verdictHtml = `<span class="verdict-badge ${cls}">${p.correct ? '命中' : '误判'}</span>`;
    const sorted = p.probs
      .map((v, i) => ({ i, v }))
      .sort((a, b) => b.v - a.v);
    probsHtml = `
      <div class="section-label">类别概率</div>
      <div class="prob-list">
        ${sorted
          .map(({ i, v }) => {
            const isPred = i === p.predLabel;
            const isTrue = i === t.trueLabel;
            return `<div class="prob-row ${isPred ? 'is-pred' : ''} ${isTrue ? 'is-true' : ''}">
              <span class="prob-name">${CLASS_NAMES[i]}</span>
              <span class="prob-bar"><i style="width:${(v * 100).toFixed(1)}%"></i></span>
              <span class="prob-val">${(v * 100).toFixed(1)}%</span>
            </div>`;
          })
          .join('')}
      </div>`;
    featHtml = renderFeatureBars(t, state.holdout);
  } else {
    verdictHtml = `<span class="verdict-badge ok" style="background:#2a3a46;color:#9fb3c2">真值视图</span>`;
    probsHtml = `<p class="empty">切换到某次训练结果视图，可查看逐格预测概率与判定依据。</p>`;
    featHtml = renderFeatureBars(t, state.holdout);
  }

  body.innerHTML = `
    <div class="drawer-title">
      <div>
        <h3>裁切 #${String(idx).padStart(4, '0')}</h3>
        <div class="sub">网格 (${t.gx}, ${t.gy}) · 像素偏移 (${t.x}, ${t.y})</div>
      </div>
      ${verdictHtml}
    </div>

    <div class="crop-preview">
      <canvas id="crop-canvas" width="48" height="48"></canvas>      <dl class="loc-table">
        <dt>所属湖泊</dt><dd>${lake.name}</dd>
        <dt>湖泊编号</dt><dd>${lake.id}</dd>
        <dt>分区</dt><dd>${lake.region}</dd>
        <dt>裁切边长</dt><dd>${state.config.tileSize} px</dd>
        <dt>真值底质</dt><dd>${trueName} · ${CLASS_EN[t.trueLabel]}</dd>
        ${run ? `<dt>预测底质</dt><dd>${CLASS_NAMES[run.predictions[idx].predLabel]}</dd>` : ''}
      </dl>
    </div>

    <div class="provenance">
      <span class="pin"></span>
      <span>此格来自 <b>${lake.name}</b> 的整湖留出，验证阶段仅作评测，从未进入训练池${
        tileMatched ? '（审计通过，0 泄漏）' : ''
      }。</span>
    </div>

    ${probsHtml}
    ${featHtml}
  `;

  paintCrop(t);
}

function renderFeatureBars(tile, holdout) {
  const names = holdout.featureNames || [];
  const centroid = (holdout.classFeatMean || [])[tile.trueLabel] || [];
  // show a compact subset of the descriptor that best explains substrate
  const show = [0, 1, 2, 3, 4, 5, 8, 9, 12];
  const rows = show
    .filter((k) => names[k])
    .map((k) => {
      const v = tile.feat[k];
      const c = centroid[k] ?? 0;
      // relative deviation from class centroid, clamped to +-60%
      const rel = c !== 0 ? Math.max(-0.6, Math.min(0.6, (v - c) / Math.abs(c))) : 0;
      const width = Math.abs(rel) * (100 / 0.6) * 0.5;
      const left = rel >= 0 ? 50 : 50 - width;
      return `<div class="feature-row">
        <span class="fn" title="${names[k]}">${names[k]}</span>
        <span class="feature-bar"><i style="left:${left}%;width:${width}%;background:${
          rel >= 0 ? 'var(--accent)' : 'var(--warn)'
        }"></i></span>
        <span class="fv">${rel >= 0 ? '+' : ''}${(rel * 100).toFixed(0)}%</span>
      </div>`;
    })
    .join('');
  return `
    <div class="section-label">判定依据 · 相对本类质心偏离</div>
    <div class="feature-list">${rows}</div>`;
}

function paintCrop(tile) {
  const c = $('#crop-canvas');
  if (!c || !state.lakeImage) return;
  const cctx = c.getContext('2d');
  cctx.imageSmoothingEnabled = false;
  cctx.clearRect(0, 0, c.width, c.height);
  // draw from the lake master at native tile resolution
  const sx = (tile.x / state.config.masterSize) * state.lakeImage.naturalWidth;
  const sy = (tile.y / state.config.masterSize) * state.lakeImage.naturalHeight;
  const sw = (state.config.tileSize / state.config.masterSize) * state.lakeImage.naturalWidth;
  const sh = (state.config.tileSize / state.config.masterSize) * state.lakeImage.naturalHeight;
  cctx.drawImage(state.lakeImage, sx, sy, sw, sh, 0, 0, c.width, c.height);
}

// ---------------------------------------------------------------------------
// summary / compare
// ---------------------------------------------------------------------------

function renderSummaryPlaceholder() {
  $('#summary').hidden = true;
}

function renderSummary() {
  const els = $('#summary');
  const run = state.view === 'truth' ? null : state.runs[state.view];
  if (!run) {
    els.hidden = true;
    return;
  }
  els.hidden = false;
  const acc = (run.accuracy * 100).toFixed(1);
  const score = (run.meanScore * 100).toFixed(1);
  const time = (run.elapsedMs / 1000).toFixed(2);
  const modeName = run.mode === 'parallel' ? '四席并行' : '集中训练';
  els.innerHTML = `
    <div class="metric accent">
      <div class="lab">${modeName} · 准确件数</div>
      <div class="val">${run.correct}<small> / ${run.total}</small></div>
    </div>
    <div class="metric">
      <div class="lab">留出准确率</div>
      <div class="val">${acc}<small> %</small></div>
    </div>
    <div class="metric">
      <div class="lab">平均逐格得分</div>
      <div class="val">${score}<small> %</small></div>
    </div>
    <div class="metric">
      <div class="lab">用时 · ${run.withinLimit ? '在限内' : '超限'}</div>
      <div class="val">${time}<small> s</small></div>
    </div>`;
}

function resetCompare() {
  $('#compare').innerHTML =
    '<p class="empty">先分别运行两种训练模式，这里会核对准确件数与逐格得分差。</p>';
}

function updateCompare() {
  const a = state.runs.centralized;
  const b = state.runs.parallel;
  const box = $('#compare');
  if (!a || !b || a.holdoutId !== b.holdoutId) {
    const have = [];
    if (a) have.push('集中');
    if (b) have.push('并行');
    box.innerHTML = `<p class="empty">已完成：${have.join('、')}。${
      have.length === 1 ? '再跑另一种模式即可对比。' : '两种模式需针对同一留出湖。'
    }</p>`;
    return;
  }
  let maxDiff = 0;
  for (let i = 0; i < a.predictions.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(a.predictions[i].score - b.predictions[i].score));
  }
  const equalCount = a.correct === b.correct;
  const tolerable = maxDiff < state.config.scoreTolerance;
  const sameWeights = a.weightHash === b.weightHash;

  box.innerHTML = `
    <div class="cmp-big">
      <span class="num ${equalCount ? 'ok' : 'bad'}">${a.correct} = ${b.correct}</span>
      <span class="cap">准确件数${equalCount ? '完全相等' : '不相等'}</span>
    </div>
    <div class="cmp-row"><span class="k">逐格得分最大差</span>
      <span class="v ${tolerable ? 'ok' : 'bad'}" style="color:${tolerable ? 'var(--good)' : 'var(--bad)'}">${maxDiff.toExponential(2)}</span></div>
    <div class="cmp-row"><span class="k">容差上限</span><span class="v">${state.config.scoreTolerance}</span></div>
    <div class="cmp-row"><span class="k">权重哈希一致</span>
      <span class="pill ${sameWeights ? 'ok' : 'bad'}">${sameWeights ? '逐位一致' : '不一致'}</span></div>
    <div class="cmp-row"><span class="k">集中 / 并行用时</span>
      <span class="v">${(a.elapsedMs / 1000).toFixed(2)}s / ${(b.elapsedMs / 1000).toFixed(2)}s</span></div>
    <div class="cmp-row"><span class="k">并行 ≤ ${state.config.timeLimitMs / 1000}s</span>
      <span class="pill ${b.withinLimit ? 'ok' : 'bad'}">${(b.elapsedMs / 1000).toFixed(2)}s</span></div>`;
}

// ---------------------------------------------------------------------------

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

boot().catch((err) => {
  console.error(err);
  document.body.insertAdjacentHTML(
    'beforeend',
    `<div style="position:fixed;bottom:16px;left:16px;background:#3a1a1a;color:#f0c0c0;padding:10px 14px;border-radius:8px;font-family:monospace">启动失败：${err.message}</div>`,
  );
});
