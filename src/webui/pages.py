# -*- coding: utf-8 -*-
"""WebUI 内嵌单页前端（HTML/CSS/JS，从 scripts/webui.py 原样拆出，issue #1 P4-2）。"""

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Go-AI 围棋对弈</title>
<style>
  :root {
    --bg:#f4f1eb; --card:#fff; --card-border:#e2ddd5;
    --txt:#2c2c2c; --dim:#777; --accent:#4a6fa5; --green:#3a9a5a;
    --warn:#d4920b; --red:#c0392b; --board-line:#8b6914;
    --shadow:0 2px 12px rgba(0,0,0,.08);
  }
  * { box-sizing: border-box; }
  body { background:var(--bg); color:var(--txt); font-family:"Segoe UI","Microsoft YaHei",sans-serif;
         margin:0; padding:20px; display:flex; flex-wrap:wrap; gap:20px; align-items:flex-start; }
  #boardWrap { position:relative; background:#e8c96a; padding:12px; border-radius:12px;
               box-shadow:0 6px 24px rgba(0,0,0,.18); }
  canvas { cursor:pointer; display:block; border-radius:4px; }
  #overlay { position:absolute; inset:12px; border-radius:8px;
             background:rgba(244,241,235,.88); backdrop-filter:blur(4px);
             display:flex; align-items:center; justify-content:center; }
  #overlay.hidden { display:none; }
  .over-card { text-align:center; }
  #overTitle { font-size:24px; font-weight:bold; color:var(--accent); margin-bottom:6px; }
  #overSub { font-size:13px; color:var(--dim); margin-bottom:16px; }
  #panel { width:380px; display:flex; flex-direction:column; gap:12px; }
  #side { width:320px; display:flex; flex-direction:column; gap:12px; }
  .card { background:var(--card); border:1px solid var(--card-border); border-radius:12px;
          padding:14px 16px; box-shadow:var(--shadow); }
  h2 { margin:0 0 10px; font-size:12px; color:var(--dim); letter-spacing:.08em; text-transform:uppercase; }
  .status-card { display:flex; justify-content:space-between; align-items:center;
                 font-size:13px; padding:10px 14px; }
  #turn b { color:var(--accent); }
  #mvcount { color:var(--dim); font-variant-numeric:tabular-nums; }
  table { width:100%; border-collapse:collapse; font-size:12px; font-variant-numeric:tabular-nums; }
  td, th { padding:4px 6px; text-align:left; border-bottom:1px solid var(--card-border); }
  th { color:var(--dim); font-weight:500; }
  tr:last-child td { border-bottom:none; }
  .mv { font-family:Consolas,monospace; color:var(--accent); }
  .bar { height:10px; background:#e8e4dc; border-radius:5px; overflow:hidden; margin:5px 0; }
  .bar > div { height:100%; background:linear-gradient(90deg,#4a6fa5,#5bb974);
               text-align:center; font-size:10px; color:#fff; line-height:10px; transition:width .4s; }
  input, select, button {
    background:#fff; color:var(--txt); border:1px solid var(--card-border);
    border-radius:8px; padding:7px 12px; font-size:13px; cursor:pointer;
    transition:border-color .15s, background .15s; outline:none;
  }
  input:focus, select:focus { border-color:var(--accent); }
  button:hover:not(:disabled) { background:#f8f6f0; }
  button:active:not(:disabled) { transform:translateY(1px); }
  button.primary { background:var(--accent); color:#fff; border:none; font-weight:600; }
  button.primary:hover:not(:disabled) { background:#3d5f91; }
  button:disabled { opacity:.4; cursor:default; }
  #coordRow { display:flex; gap:8px; margin-bottom:10px; }
  #coordInput { flex:1; font-family:Consolas,monospace; letter-spacing:.06em; text-transform:uppercase; }
  #thinking { color:var(--warn); font-size:13px; min-height:20px; display:flex;
              align-items:center; gap:6px; }
  #thinking.busy::before { content:''; width:8px; height:8px; border-radius:50%; flex:none;
                           background:var(--warn); animation:pulse 1s ease-in-out infinite; }
  @keyframes pulse { 0%,100% { opacity:.25; transform:scale(.75); }
                     50% { opacity:1; transform:scale(1.1); } }
  #log { font-size:11px; color:var(--dim); max-height:180px; overflow-y:auto;
         font-family:Consolas,monospace; white-space:pre-wrap; font-variant-numeric:tabular-nums; }
  .stat { display:flex; justify-content:space-between; font-size:13px; padding:3px 0;
          font-variant-numeric:tabular-nums; }
  .stat b { color:var(--accent); font-weight:600; }
  #err { color:var(--red); font-size:12px; min-height:16px; }
  #toast { position:absolute; left:50%; bottom:24px; transform:translateX(-50%);
           background:rgba(44,44,44,.88); color:#fff;
           padding:6px 16px; border-radius:20px; font-size:12px; transition:opacity .3s;
           pointer-events:none; white-space:nowrap; }
  #toast.hidden { opacity:0; }
  #ctrlRow { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  #ctrlRow label { font-size:13px; display:flex; align-items:center; gap:4px; }
</style>
</head>
<body>
<div id="boardWrap">
  <canvas id="bd" width="660" height="660"></canvas>
  <div id="toast" class="hidden"></div>
  <div id="overlay" class="hidden">
    <div class="over-card">
      <div id="overTitle"></div>
      <div id="overSub"></div>
      <button class="primary" id="btnAgain">再来一局</button>
    </div>
  </div>
</div>
<div id="panel">
  <div class="card status-card">
    <span id="turn">—</span>
    <span id="lead"></span>
    <span id="mvcount"></span>
  </div>
  <div class="card">
    <h2>落子坐标</h2>
    <div id="coordRow">
      <input id="coordInput" type="text" placeholder="例如 16O 或 O16" maxlength="4">
      <button id="btnCoord" class="primary">落子</button>
    </div>
    <h2 style="margin-top:14px">控制</h2>
    <div id="ctrlRow">
      <label>模式
        <select id="mode">
          <option value="hybrid" __SEL_HYBRID__>策略+少量MCTS</option>
          <option value="mcts" __SEL_MCTS__>MCTS 搜索</option>
          <option value="policy" __SEL_POLICY__>纯策略（无搜索）</option>
        </select>
      </label>
      <label>先后手
        <select id="color">
          <option value="black">你执黑</option>
          <option value="white">你执白</option>
        </select>
      </label>
      <label>模拟数
        <select id="sims">
          <option selected>50</option><option>400</option><option>800</option><option>1600</option>
        </select>
      </label>
    </div>
    <div style="display:flex; gap:8px; margin-top:12px; flex-wrap:wrap;">
      <button class="primary" id="btnAI">AI 落子</button>
      <button id="btnPass">停一手</button>
      <button id="btnUndo">悔棋</button>
      <button id="btnReset">新对局</button>
    </div>
    <div id="thinking"></div>
    <div id="err"></div>
  </div>
  <div class="card">
    <h2>AI 评估（最近一步）</h2>
    <div class="stat"><span>着法</span><b id="stMove">-</b></div>
    <div class="stat"><span>AI 胜率</span><b id="stWin">-</b></div>
    <div class="bar"><div id="winBar" style="width:50%">50%</div></div>
    <div class="stat" style="margin-top:6px"><span id="stVisitsLabel">总访问 / 模拟数</span><b id="stVisits">-</b></div>
    <div class="stat"><span>搜索耗时</span><b id="stTime">-</b></div>
    <div class="stat"><span>吞吐 (sims/s)</span><b id="stSps">-</b></div>
  </div>
  <div class="card">
    <h2>胜率曲线（你方视角）</h2>
    <canvas id="wrChart" width="348" height="100" style="width:100%; display:block;"></canvas>
  </div>
</div>
  <div id="side">
    <div class="card">
      <h2>AI 局势分析</h2>
      <div id="analysisBox" style="font-size:13px; line-height:1.6; color:var(--txt);">
        <span style="color:var(--dim);">等待 AI 落子后显示分析…</span>
      </div>
    </div>
    <div class="card">
      <h2>候选着法</h2>
      <table><thead id="candHead"></thead><tbody id="cand"></tbody></table>
    </div>
    <div class="card"><h2>日志</h2><div id="log"></div></div>
  </div>
<script>
const N = 19, PAD = 34, CS = (660 - PAD * 2) / (N - 1);
const cv = document.getElementById('bd'), ctx = cv.getContext('2d');
let S = null, thinking = false;
let ripple = null, lastStateKey = null, toastTimer = null;
let hover = null;   // 鼠标悬停交叉点（落子虚影），{r,c} 或 null

const STARS = [[3,3],[3,9],[3,15],[9,3],[9,9],[9,15],[15,3],[15,9],[15,15]].filter(
  (v,i,a) => a.findIndex(x => x[0]===v[0]&&x[1]===v[1]) === i);

function modeSel(){ return document.getElementById('mode').value; }
function xy(rc){ return {x: PAD + rc*CS, y: PAD + rc*CS}; }

// ---- 棋盘底图（离屏预渲染一次） ----
const wood = document.createElement('canvas'); wood.width = wood.height = 660;
(function(){
  const w = wood.getContext('2d');
  // 浅木纹底色
  const g = w.createLinearGradient(0, 0, 660, 660);
  g.addColorStop(0, '#e8c96a'); g.addColorStop(0.5, '#dfb855'); g.addColorStop(1, '#d4a843');
  w.fillStyle = g; w.fillRect(0, 0, 660, 660);
  // 细微木纹
  w.strokeStyle = 'rgba(160,110,30,.07)';
  for (let y = 3; y < 664; y += 5){
    w.beginPath();
    for (let x = 0; x <= 660; x += 18){
      const yy = y + Math.sin((x + y * 7) * 0.022) * 1.8;
      x === 0 ? w.moveTo(x, yy) : w.lineTo(x, yy);
    }
    w.stroke();
  }
  // 边缘暗角
  const v = w.createRadialGradient(330, 330, 200, 330, 330, 490);
  v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, 'rgba(80,50,10,.12)');
  w.fillStyle = v; w.fillRect(0, 0, 660, 660);
})();

function drawStone(v, p, q, R){
  ctx.save();
  ctx.shadowColor = 'rgba(0,0,0,.35)'; ctx.shadowBlur = 5; ctx.shadowOffsetY = 2;
  const g = ctx.createRadialGradient(p.x - R*0.3, q.y - R*0.35, R*0.08, p.x, q.y, R);
  if (v === 1){ // 黑子
    g.addColorStop(0, '#555'); g.addColorStop(0.6, '#1a1a1a'); g.addColorStop(1, '#080808');
  } else { // 白子
    g.addColorStop(0, '#ffffff'); g.addColorStop(0.7, '#f0f0f0'); g.addColorStop(1, '#d8d8d8');
  }
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(p.x, q.y, R, 0, 2*Math.PI); ctx.fill();
  ctx.restore();
}

function draw(){
  ctx.drawImage(wood, 0, 0);
  // 网格线
  ctx.strokeStyle = '#7a5c1a'; ctx.lineWidth = 0.8;
  for (let i=0;i<N;i++){
    const p = xy(i);
    ctx.beginPath(); ctx.moveTo(PAD, p.y); ctx.lineTo(660-PAD, p.y); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(p.x, PAD); ctx.lineTo(p.x, 660-PAD); ctx.stroke();
  }
  // 边框加粗
  ctx.strokeStyle = '#5a4210'; ctx.lineWidth = 2;
  ctx.strokeRect(PAD, PAD, 660-PAD*2, 660-PAD*2);
  // 星位
  ctx.fillStyle = '#5a3e08';
  for (const [r,c] of STARS){ const p = xy(c), q = xy(r);
    ctx.beginPath(); ctx.arc(p.x, q.y, 3.2, 0, 2*Math.PI); ctx.fill(); }
  // 坐标标注
  ctx.fillStyle = '#6b4f12'; ctx.font = '11px "Segoe UI",sans-serif';
  for (let i=0;i<N;i++){
    const p = xy(i);
    ctx.fillText(String.fromCharCode(65+i), p.x - 4, 14);
    ctx.fillText(String(N-i), 7, p.y + 4);
  }
  if (!S) return;
  const B = S.board, R = CS*0.46;
  for (let i=0;i<N*N;i++){
    const v = B[i]; if (v===0) continue;
    const r = Math.floor(i/N), c = i%N;
    drawStone(v, xy(c), xy(r), R);
  }
  // 最后一手红圈
  if (S.last_move && S.last_move !== 'pass'){
    const p = xy(S.last_move[1]), q = xy(S.last_move[0]);
    if (ripple){
      const k = Math.min(1, (performance.now() - ripple.t0) / 380);
      ctx.beginPath(); ctx.arc(p.x, q.y, R*(1 + 0.5*k), 0, 2*Math.PI);
      ctx.strokeStyle = 'rgba(192,57,43,' + ((1-k)*0.7).toFixed(3) + ')';
      ctx.lineWidth = 2.2; ctx.stroke(); ctx.lineWidth = 1;
      if (k < 1) requestAnimationFrame(draw);
    }
    ctx.beginPath(); ctx.arc(p.x, q.y, R-2, 0, 2*Math.PI);
    ctx.strokeStyle = '#c0392b'; ctx.lineWidth = 2; ctx.stroke(); ctx.lineWidth = 1;
  }
  // ---- 美化后的候选热力 ----
  const candsList = S.candidates || [];
  if (candsList.length){
    const mx = Math.max(...candsList.map(x => x.visits), 1);
    for (const cd of candsList){
      if (B[cd.r*N+cd.c] !== 0) continue;
      const p = xy(cd.c), q = xy(cd.r);
      const ratio = cd.visits / mx;
      const rad = CS * (0.14 + 0.22 * ratio);
      // 半透明圆圈，颜色随 visits 深浅变化
      const alpha = 0.18 + 0.42 * ratio;
      ctx.beginPath(); ctx.arc(p.x, q.y, rad, 0, 2*Math.PI);
      ctx.fillStyle = `rgba(58,154,90,${alpha.toFixed(2)})`;
      ctx.fill();
      // 小数字
      ctx.fillStyle = `rgba(20,60,30,${(0.5 + 0.4*ratio).toFixed(2)})`;
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.font = `${Math.round(9 + 3*ratio)}px Consolas,monospace`;
      const label = modeSel()==='policy' ? (cd.prior*100).toFixed(0)+'%' : cd.visits;
      ctx.fillText(label, p.x, q.y);
      ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
    }
  }
  // ---- 鼠标落子虚影：半透明棋子提示「点这里会落在此处」 ----
  if (hover && S.board[hover.r*N+hover.c] === 0){
    // 该点若为候选着法（上面画了 visits 数字），虚影更淡以免遮挡读数
    const isCand = candsList.some(cd => cd.r === hover.r && cd.c === hover.c);
    ctx.save();
    ctx.globalAlpha = isCand ? 0.28 : 0.45;
    drawStone(S.human_color, xy(hover.c), xy(hover.r), R);
    ctx.restore();
    ctx.globalAlpha = 1;
  }
}

function candHeader(mode){
  const cols = { mcts:   ['着法','visits','prior','AI胜率'],
                  hybrid: ['着法','visits','策略%','得分','胜率'],
                  policy: ['着法','策略%','AI胜率'] }[mode];
  document.getElementById('candHead').innerHTML =
    '<tr>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr>';
}

function candRow(mode, cd){
  const mv = `<td class="mv">${String.fromCharCode(65+cd.c)}${N-cd.r}</td>`;
  const win = `<td>${(cd.ai_winrate*100).toFixed(0)}%</td>`;
  const pr = `<td>${(cd.prior*100).toFixed(1)}%</td>`;
  if (mode === 'mcts')
    return `<tr>${mv}<td>${cd.visits}</td>${pr}${win}</tr>`;
  if (mode === 'hybrid')
    return `<tr>${mv}<td>${cd.visits}</td>${pr}<td>${cd.score!==undefined?cd.score:'-'}</td>${win}</tr>`;
  return `<tr>${mv}${pr}${win}</tr>`;
}

function showToast(msg){
  const t = document.getElementById('toast');
  t.textContent = msg; t.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.add('hidden'), 2200);
}

function maybeRipple(){
  const key = S.move_count + ':' + JSON.stringify(S.last_move);
  if (key === lastStateKey) return;
  lastStateKey = key;
  if (S.last_move === 'pass'){
    showToast(S.ai_info && S.ai_info.move === 'pass' ? 'AI 虚着' : '你虚着一手');
  } else if (S.last_move){
    ripple = {r: S.last_move[0], c: S.last_move[1], t0: performance.now()};
    requestAnimationFrame(draw);
  }
}

function updateStatus(){
  const turn = document.getElementById('turn'), lead = document.getElementById('lead');
  document.getElementById('mvcount').textContent = `第 ${S.move_count} 手`;
  const you = S.human_color === 1 ? '黑' : '白';
  const ai = S.human_color === 1 ? '白' : '黑';
  if (S.over){ turn.innerHTML = '对局结束'; lead.textContent = ''; return; }
  if (thinking){ turn.innerHTML = `AI（${ai}）思考中…`; }
  else { turn.innerHTML = S.to_play === 1 ? `轮到你 <b>执${you}</b>` : `轮到 AI <b>执${ai}</b>`; }
  const L = S.lead;
  if (L === undefined || L === null) lead.textContent = '';
  else if (L > 0) lead.textContent = `形势 黑+${L.toFixed(1)}`;
  else if (L < 0) lead.textContent = `形势 白+${(-L).toFixed(1)}`;
  else lead.textContent = '形势 均势';
}

function updateOverlay(){
  const ov = document.getElementById('overlay');
  if (S.over && S.score !== null && S.score !== undefined){
    document.getElementById('overTitle').textContent =
      S.score > 0 ? '你赢了 · 黑胜' : '你输了 · 白胜';
    document.getElementById('overSub').textContent =
      `黑-白 = ${S.score>0?'+':''}${S.score.toFixed(1)} · 共 ${S.move_count} 手`;
    ov.classList.remove('hidden');
  } else {
    ov.classList.add('hidden');
  }
}

function render(){
  if (!S) return;
  const mode = modeSel();
  maybeRipple();
  candHeader(mode);
  updateStatus();
  updateOverlay();
  document.getElementById('stMove').textContent = S.ai_info ? S.ai_info.move : '-';
  document.getElementById('stWin').textContent = S.ai_info ? (Math.max(0, Math.min(1, S.ai_info.ai_winrate))*100).toFixed(1)+'%' : '-';
  const wr = S.ai_info ? Math.max(0, Math.min(1, S.ai_info.ai_winrate)) : 0.5;
  const bar = document.getElementById('winBar');
  bar.style.width = (wr*100).toFixed(0)+'%'; bar.textContent = (wr*100).toFixed(0)+'%';
  document.getElementById('stVisitsLabel').textContent =
    {mcts:'总访问 / 模拟数', hybrid:'根 visits / 模拟数', policy:'推理方式'}[mode];
  document.getElementById('stVisits').textContent = !S.ai_info ? '-' :
    (mode === 'policy' ? '单次前向' : `${S.ai_info.visits} / ${S.ai_info.simulations}`);
  document.getElementById('stTime').textContent = S.ai_info ? S.ai_info.elapsed+' s' : '-';
  document.getElementById('stSps').textContent = S.ai_info ? S.ai_info.sps : '-';
  const tb = document.getElementById('cand'); tb.innerHTML = '';
  for (const cd of (S.candidates||[])){
    const tr = document.createElement('tr');
    tr.innerHTML = candRow(mode, cd);
    tb.appendChild(tr);
  }
  document.getElementById('log').textContent = (S.log||[]).map(l =>
    `[${l.move}] ${l.mode==='policy' ? '前向' : 'visits '+l.visits+'/'+l.simulations} ` +
    `win ${(l.ai_winrate*100).toFixed(0)}% ${l.elapsed}s`).join('\n');
  // 渲染 AI 分析面板
  const ab = document.getElementById('analysisBox');
  if (S.analysis) {
    const a = S.analysis;
    let html = `<div style="margin-bottom:8px;">${a.winrate_text}</div>`;
    html += `<div style="margin-bottom:8px; color:var(--accent); font-weight:600;">${a.recommendation}</div>`;
    html += `<div style="margin-bottom:8px; font-size:12px; color:var(--dim);">${a.lead_text}</div>`;
    if (a.top_candidates && a.top_candidates.length > 0) {
      html += `<div style="font-size:12px; color:var(--dim); margin-top:6px;">AI 思考要点：</div>`;
      html += `<div style="font-size:12px; font-family:Consolas,monospace;">`;
      a.top_candidates.forEach((c, i) => {
        html += `<div style="color:${i===0?'var(--green)':'var(--dim)'};">${i+1}. ${c.mv} — ${(c.winrate*100).toFixed(0)}% 胜率 · ${c.visits} 次访问</div>`;
      });
      html += `</div>`;
    }
    ab.innerHTML = html;
  } else {
    ab.innerHTML = '<span style="color:var(--dim);">等待 AI 落子后显示分析…</span>';
  }
  document.getElementById('btnUndo').disabled = thinking || !(S.move_count > 0);
  draw();
  drawWr();
}

function drawWr(){
  const c = document.getElementById('wrChart'), g = c.getContext('2d');
  const W = c.width, H = c.height, Lft = 34, Rt = 8, Tp = 8, Bt = 16;
  g.clearRect(0, 0, W, H);
  g.strokeStyle = '#d8d3cb'; g.fillStyle = '#999';
  g.font = '10px Consolas,monospace'; g.lineWidth = 1;
  for (const [v, lab] of [[1, '100%'], [0.5, '50%'], [0, '0%']]){
    const y = Tp + (H - Tp - Bt) * (1 - v);
    g.beginPath(); g.moveTo(Lft, y); g.lineTo(W - Rt, y); g.stroke();
    g.textAlign = 'right'; g.fillText(lab, Lft - 4, y + 3);
  }
  const pts = S ? (S.wr_hist || []) : [];
  if (!pts.length){
    g.textAlign = 'center'; g.fillStyle = '#bbb';
    g.fillText('AI 每落一手记录一次你方胜率', W / 2, H / 2 + 3);
    return;
  }
  const maxX = Math.max(pts[pts.length - 1].mc, 20);
  const X = mc => Lft + (W - Lft - Rt) * mc / maxX;
  const Y = wr => Tp + (H - Tp - Bt) * (1 - Math.max(0, Math.min(1, wr)));
  const hp = pts.map(p => ({x: X(p.mc), y: Y(Math.max(0, Math.min(1, 1 - p.wr)))}));
  g.beginPath(); g.moveTo(hp[0].x, Y(0.5));
  hp.forEach(p => g.lineTo(p.x, p.y));
  g.lineTo(hp[hp.length - 1].x, Y(0.5)); g.closePath();
  g.fillStyle = 'rgba(74,111,165,.12)'; g.fill();
  g.beginPath(); hp.forEach((p, i) => i ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y));
  g.strokeStyle = '#4a6fa5'; g.lineWidth = 2; g.stroke(); g.lineWidth = 1;
  for (let i = 1; i < pts.length; i++){
    const wrPrev = 1 - pts[i-1].wr, wrCur = 1 - pts[i].wr;
    if (Math.abs(wrCur - wrPrev) > 0.2){
      g.beginPath(); g.arc(hp[i].x, hp[i].y, 3.2, 0, 2*Math.PI);
      g.fillStyle = '#c0392b'; g.fill();
    }
  }
  const last = hp[hp.length - 1];
  g.beginPath(); g.arc(last.x, last.y, 3, 0, 2*Math.PI); g.fillStyle = '#4a6fa5'; g.fill();
  g.textAlign = 'left'; g.fillStyle = '#555';
  g.fillText(pts[pts.length-1].mc + '手', W - Rt - 26, H - 4);
  const wrNow = 1 - pts[pts.length - 1].wr;
  g.fillText((wrNow*100).toFixed(0) + '%', Math.min(last.x + 5, W - 32), Math.max(12, last.y + 3));
}

function setBusy(b){
  thinking = b;
  const mode = modeSel();
  const tips = {policy: 'AI 单次前向推理', hybrid: 'AI 策略+少量MCTS'};
  const el = document.getElementById('thinking');
  el.classList.toggle('busy', b);
  el.textContent = b ? (tips[mode] || 'AI 正在 MCTS 搜索') : '';
  document.getElementById('btnAI').disabled = b;
  document.getElementById('btnPass').disabled = b;
  document.getElementById('btnUndo').disabled = b || !(S && S.move_count > 0);
  render();
}

async function post(url, body){
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'},
                              body: JSON.stringify(body||{})});
  const j = await r.json();
  if (j.error){ document.getElementById('err').textContent = j.error; return null; }
  document.getElementById('err').textContent = '';
  S = j; render(); return j;
}

// ---- 坐标解析：支持 16O, O16, p16, P16, 16,o 等格式 ----
const ordA = 'a'.charCodeAt(0);
function parseCoord(s){
  s = s.trim().toLowerCase().replace(/[\s,]/g, '');
  if (!s || s === 'pass' || s === 'resign') return null;
  if (s.length < 2 || s.length > 3) return null;
  // 提取字母部分和数字部分
  const letters = s.replace(/[0-9]/g, '');
  const digits = s.replace(/[a-t]/g, '');
  if (!letters || !digits) return null;
  const col = letters.charCodeAt(0) - ordA;
  const rowNum = parseInt(digits, 10);
  // 支持两种顺序：数字先行(16O → row=16, col=O) 或 字母先行(O16 → col=O, row=16)
  // 统一：字母代表列，数字代表行号（从1开始），返回扁平坐标
  const r = N - rowNum;  // 行号 1=顶部(行0)，19=底部(行18)
  const c = col;
  if (r < 0 || r >= N || c < 0 || c >= N) return null;
  return r * N + c;
}

// 鼠标事件坐标 → 画布 660 内部坐标（click 与 mousemove 共用）
function canvasPoint(e){
  const rect = cv.getBoundingClientRect();
  return {mx: e.clientX - rect.left, my: e.clientY - rect.top};
}

// 命中交叉点判定：click 与 mousemove 共用，保证「看得见虚影就点得中」
function hitTest(mx, my){
  const c = Math.round((mx - PAD)/CS), r = Math.round((my - PAD)/CS);
  if (r<0||r>=N||c<0||c>=N) return null;
  const p = xy(c), q = xy(r);
  if (Math.hypot(mx-p.x, my-q.y) > CS*0.45) return null;
  if (!S || S.board[r*N+c] !== 0) return null;
  return {r, c};
}

// 当前是否处于「人可落子」状态（虚影与点击的共同前置条件）
function humanCanPlay(){
  return !thinking && S && !S.over && S.to_play === S.human_color;
}

cv.addEventListener('click', async (e) => {
  if (!humanCanPlay()) return;
  const {mx, my} = canvasPoint(e);
  const hit = hitTest(mx, my);
  if (!hit) return;
  setBusy(true);
  const st = await post('/api/human_move', {move: hit.r*N+hit.c});
  if (st && !st.over && st.to_play !== S.human_color) await aiTurn();
  setBusy(false);
});

// ---- 鼠标落子虚影：仅在「轮到人走 + 该交叉点为空」时显示半透明棋子 ----
cv.addEventListener('mousemove', (e) => {
  const {mx, my} = canvasPoint(e);
  const hit = humanCanPlay() ? hitTest(mx, my) : null;
  const changed = (!!hit !== !!hover) || (hit && hover && (hit.r !== hover.r || hit.c !== hover.c));
  hover = hit;
  if (changed) draw();
});
cv.addEventListener('mouseleave', () => {
  if (hover){ hover = null; draw(); }
});

// 坐标输入落子
document.getElementById('btnCoord').onclick = async () => {
  if (thinking) return;
  const raw = document.getElementById('coordInput').value.trim();
  if (!raw) return;
  const mv = parseCoord(raw);
  if (mv === null){ showToast('无效坐标，格式如 16O 或 O16'); return; }
  setBusy(true);
  const st = await post('/api/human_move', {move: mv});
  document.getElementById('coordInput').value = '';
  if (st && st.error){ showToast(st.error); setBusy(false); return; }
  if (st && !st.over && st.to_play !== S.human_color) await aiTurn();
  setBusy(false);
};
document.getElementById('coordInput').addEventListener('keydown', async (e) => {
  if (e.key === 'Enter'){
    e.preventDefault();
    document.getElementById('btnCoord').click();
  }
});

let pollTimer = null;
function stopProgressPoll(){
  if (pollTimer){ clearInterval(pollTimer); pollTimer = null; }
}
function startProgressPoll(){
  stopProgressPoll();
  pollTimer = setInterval(async () => {
    try {
      const j = await fetch('/api/search_progress').then(r => r.json());
      if (j.progress && S && thinking){
        S.candidates = j.progress.candidates;
        document.getElementById('thinking').textContent =
          `AI 搜索中… ${j.progress.sims} 模拟`;
        draw();
      }
    } catch(e){}
  }, 120);
}

async function aiTurn(){
  const mode = modeSel();
  const sims = parseInt(document.getElementById('sims').value);
  if (mode !== 'policy') startProgressPoll();
  const st = await post('/api/ai_move', {simulations: sims, mode: mode});
  stopProgressPoll();
  if (st && st.over && st.score !== null){
    document.getElementById('thinking').textContent = '';
  }
}

document.getElementById('btnAI').onclick = async () => {
  if (thinking) return; setBusy(true);
  await aiTurn(); setBusy(false);
};
document.getElementById('btnPass').onclick = async () => {
  if (thinking) return; setBusy(true);
  const st = await post('/api/human_pass', {});
  if (st && !st.over && st.to_play !== S.human_color) await aiTurn();
  setBusy(false);
};
document.getElementById('btnUndo').onclick = async () => {
  if (thinking) return; setBusy(true);
  await post('/api/undo', {});
  setBusy(false);
};
document.getElementById('btnReset').onclick = newGame;
document.getElementById('btnAgain').onclick = newGame;
async function newGame(){
  if (thinking) return; setBusy(true);
  const color = document.getElementById('color').value;
  const st = await post('/api/reset', {color: color});
  setBusy(false);
  if (st && !st.over && st.to_play !== st.human_color){ setBusy(true); await aiTurn(); setBusy(false); }
}
document.getElementById('color').addEventListener('change', async function(){
  if (thinking){ this.value = S && S.human_color === 1 ? 'black' : 'white'; return; }
  await newGame();
});
document.getElementById('mode').addEventListener('change', function(){
  document.getElementById('sims').disabled = (this.value !== 'mcts');
  render();
});
document.getElementById('sims').disabled =
  (document.getElementById('mode').value !== 'mcts');

(async () => { const s = await fetch('/api/state').then(r=>r.json()); S = s;
  document.getElementById('color').value = S.human_color === -1 ? 'white' : 'black';
  render(); })();
</script>
</body>
</html>
"""
