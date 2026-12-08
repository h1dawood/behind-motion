/* Behind Motion - web interface logic */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const canvas = $("canvas"), ctx = canvas.getContext("2d");

  const COLORS = { straight: "#0A84FF", turning: "#5E5CE6", slowing: "#FF9F0A", memory: "#40C8E0" };
  const NAMES = { straight: "Straight", turning: "Turning", slowing: "Slowing", memory: "Memory" };

  const S = {
    sid: null, meta: null, result: null, frame: 0, playing: false, speed: 1,
    mode: "auto", selections: [], drag: null, focus: null, horizon: 2,
    layers: { fused: true, fan: true, cone: true, trail: true, ghost: true, memory: false, labels: true },
    imgs: new Map(), lastTick: 0, acc: 0,
  };

  /* ------------------------------------------------ theme */
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* ignore */ } },
  };
  function setTheme(t) {
    document.documentElement.dataset.theme = t;
    $("themeBtn").innerHTML = `<svg class="ic"><use href="#i-${t === "dark" ? "sun" : "moon"}"/></svg>`;
    store.set("bm-theme", t);
    draw();
  }
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  setTheme(store.get("bm-theme") || (prefersDark ? "dark" : "light"));
  $("themeBtn").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");

  /* ------------------------------------------------ helpers */
  function toast(msg, ms = 2600) {
    const t = $("toast"); t.textContent = msg; t.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
  }
  function veil(text, p) {
    $("veil").hidden = text == null;
    if (text != null) { $("veilText").textContent = text; $("veilBar").style.width = `${Math.round((p || 0) * 100)}%`; }
  }
  const fmt = (s) => { const m = Math.floor(s / 60); return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`; };
  async function api(path, opts) {
    const r = await fetch(path, opts);
    if (!r.ok) { let e = `Request failed (${r.status})`; try { e = (await r.json()).error || e; } catch { /* */ } throw new Error(e); }
    return r.json();
  }
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  /* ------------------------------------------------ loading a video */
  async function loadSamples() {
    try {
      const items = await api("/api/samples");
      $("samples").innerHTML = items.map((s) =>
        `<button class="list-item" data-sample="${s.name}"><svg class="ic sm"><use href="#i-film"/></svg>${s.name}<span class="meta">${s.size_mb} MB</span></button>`).join("");
      $("samples").querySelectorAll("[data-sample]").forEach((b) => (b.onclick = () => openSample(b.dataset.sample)));
      $("emptySample").hidden = !items.length;
      $("emptySample").onclick = () => items.length && openSample(items[0].name);
    } catch { $("emptySample").hidden = true; }
  }
  async function openSample(name) {
    resetVideo();
    veil("Opening sample", 0);
    const { id } = await api(`/api/sample/${encodeURIComponent(name)}`, { method: "POST" });
    await waitReady(id);
  }
  function uploadFile(file) {
    if (!file) return;
    resetVideo();
    veil("Uploading", 0);
    const fd = new FormData(); fd.append("video", file);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload");
    xhr.upload.onprogress = (e) => e.lengthComputable && veil("Uploading", e.loaded / e.total);
    xhr.onload = async () => {
      try {
        const res = JSON.parse(xhr.responseText);
        if (xhr.status !== 200) throw new Error(res.error || "Upload failed");
        await waitReady(res.id);
      } catch (e) { veil(null); toast(e.message); }
    };
    xhr.onerror = () => { veil(null); toast("Upload failed"); };
    xhr.send(fd);
  }
  async function waitReady(id) {
    for (;;) {
      const s = await api(`/api/session/${id}`);
      if (s.stage === "error") { veil(null); toast(s.error || "Could not read the video"); return; }
      if (s.stage === "ready") { S.sid = id; S.meta = s.meta; onVideoReady(s); return; }
      veil("Reading frames", s.progress);
      await sleep(300);
    }
  }
  function resetVideo() {
    S.playing = false; S.result = null; S.selections = []; S.focus = null; S.imgs.clear(); S.frame = 0;
    $("exportBtn").disabled = true; renderChips(); updateInspector(); renderScene();
  }
  function onVideoReady(s) {
    veil(null);
    canvas.width = S.meta.width; canvas.height = S.meta.height;
    canvas.hidden = false; $("empty").hidden = true; $("transport").hidden = false; $("hud").hidden = false;
    $("scrub").max = S.meta.frames - 1; $("durLbl").textContent = fmt((S.meta.frames - 1) / S.meta.fps);
    $("analyzeBtn").disabled = false;
    if (S.meta.truncated) toast("Long video: the first 3000 frames are used.");
    setMode(S.mode);
    seek(0);
  }

  $("fileInput").onchange = (e) => uploadFile(e.target.files[0]);
  $("emptyOpen").onclick = () => $("fileInput").click();
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => document.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  document.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) uploadFile(f); });

  /* ------------------------------------------------ frames */
  function frameImg(i) {
    let im = S.imgs.get(i);
    if (!im) {
      im = new Image(); im.decoding = "async";
      im.onload = () => { if (i === S.frame) draw(); };
      im.src = `/api/session/${S.sid}/frame/${i}`;
      S.imgs.set(i, im);
      if (S.imgs.size > 400) { const first = S.imgs.keys().next().value; S.imgs.delete(first); }
    }
    return im;
  }
  function preload(from, n = 24) { for (let k = from; k < Math.min(S.meta.frames, from + n); k++) frameImg(k); }
  function seek(i) {
    if (!S.meta) return;
    S.frame = Math.max(0, Math.min(S.meta.frames - 1, i | 0));
    $("scrub").value = S.frame; $("timeLbl").textContent = fmt(S.frame / S.meta.fps);
    frameImg(S.frame); preload(S.frame + 1, 12); draw();
  }

  /* ------------------------------------------------ playback */
  function setPlaying(p) {
    S.playing = p;
    $("playBtn").innerHTML = `<svg class="ic"><use href="#i-${p ? "pause" : "play"}"/></svg>`;
    if (p) { if (S.frame >= S.meta.frames - 1) seek(0); S.lastTick = performance.now(); S.acc = 0; requestAnimationFrame(tick); }
  }
  function tick(now) {
    if (!S.playing) return;
    S.acc += ((now - S.lastTick) / 1000) * S.meta.fps * S.speed; S.lastTick = now;
    if (S.acc >= 1) {
      const next = S.frame + Math.floor(S.acc);
      const im = frameImg(Math.min(next, S.meta.frames - 1));
      if (im.complete) { S.acc -= Math.floor(S.acc); seek(next); preload(next + 1, 30); } else S.acc = 1;
      if (next >= S.meta.frames - 1) { setPlaying(false); }
    }
    requestAnimationFrame(tick);
  }
  $("playBtn").onclick = () => S.meta && setPlaying(!S.playing);
  $("prevBtn").onclick = () => { setPlaying(false); seek(S.frame - 1); };
  $("nextBtn").onclick = () => { setPlaying(false); seek(S.frame + 1); };
  $("scrub").oninput = (e) => { setPlaying(false); seek(+e.target.value); };
  $("speedSeg").querySelectorAll(".seg").forEach((b) => (b.onclick = () => {
    $("speedSeg").querySelectorAll(".seg").forEach((x) => x.classList.toggle("active", x === b)); S.speed = +b.dataset.speed;
  }));
  document.addEventListener("keydown", (e) => {
    if (!S.meta || e.target.tagName === "INPUT" && e.target.type !== "range") return;
    if (e.code === "Space") { e.preventDefault(); setPlaying(!S.playing); }
    if (e.code === "ArrowRight") { setPlaying(false); seek(S.frame + (e.shiftKey ? 10 : 1)); }
    if (e.code === "ArrowLeft") { setPlaying(false); seek(S.frame - (e.shiftKey ? 10 : 1)); }
  });

  /* ------------------------------------------------ settings */
  document.querySelectorAll(".toolbar .segmented .seg").forEach((b) => (b.onclick = () => setMode(b.dataset.mode)));
  function setMode(m) {
    S.mode = m;
    document.querySelectorAll(".toolbar .segmented .seg").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
    $("selbar").hidden = !(m === "select" && S.meta);
    canvas.classList.toggle("selecting", m === "select");
    draw();
  }
  $("horizon").oninput = (e) => { S.horizon = +e.target.value; $("horizonVal").textContent = `${S.horizon.toFixed(1)} s`; draw(); };
  document.querySelectorAll("[data-layer]").forEach((c) => (c.onchange = () => { S.layers[c.dataset.layer] = c.checked; draw(); }));

  /* ------------------------------------------------ selection + picking */
  function toCanvas(e) {
    const r = canvas.getBoundingClientRect();
    return [(e.clientX - r.left) * canvas.width / r.width, (e.clientY - r.top) * canvas.height / r.height];
  }
  canvas.addEventListener("pointerdown", (e) => {
    if (!S.meta) return;
    const [x, y] = toCanvas(e);
    if (S.mode === "select") { setPlaying(false); S.drag = { x0: x, y0: y, x1: x, y1: y }; canvas.setPointerCapture(e.pointerId); return; }
    pick(x, y);
  });
  canvas.addEventListener("pointermove", (e) => { if (S.drag) { [S.drag.x1, S.drag.y1] = toCanvas(e); draw(); } });
  canvas.addEventListener("pointerup", (e) => {
    if (!S.drag) return;
    const d = S.drag; S.drag = null;
    const x = Math.min(d.x0, d.x1), y = Math.min(d.y0, d.y1), w = Math.abs(d.x1 - d.x0), h = Math.abs(d.y1 - d.y0);
    if (w < 8 || h < 8) { const [px, py] = toCanvas(e); pick(px, py); draw(); return; }
    S.selections.push({ frame: S.frame, box: [x, y, w, h] });
    renderChips(); draw();
  });
  function pick(x, y) {
    const f = S.result && S.result.frames[S.frame];
    if (!f) return;
    let best = null, bestA = Infinity;
    for (const o of f.objects) {
      const [bx, by, bw, bh] = o.box;
      if (x >= bx && x <= bx + bw && y >= by && y <= by + bh && bw * bh < bestA) { best = o; bestA = bw * bh; }
    }
    S.focus = best ? best.id : null; draw();
  }
  function renderChips() {
    $("selChips").innerHTML = S.selections.map((s, i) =>
      `<span class="chip">Object ${i + 1} at ${fmt(s.frame / (S.meta ? S.meta.fps : 25))}<button data-del="${i}" aria-label="Remove"><svg class="ic"><use href="#i-trash"/></svg></button></span>`).join("");
    $("selChips").querySelectorAll("[data-del]").forEach((b) => (b.onclick = () => { S.selections.splice(+b.dataset.del, 1); renderChips(); draw(); }));
    $("selText").textContent = S.selections.length ? "Ready. Press Analyze, or add more boxes." : "Drag a box around anything you want to follow. You can add several.";
  }

  /* ------------------------------------------------ analysis */
  $("analyzeBtn").onclick = async () => {
    if (!S.sid) return;
    if (S.mode === "select" && !S.selections.length) { toast("Drag a box around an object first."); return; }
    setPlaying(false);
    try {
      await api(`/api/session/${S.sid}/analyze`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: S.mode, selections: S.selections, horizon: 4,
          steady_frame: $("optSteady").checked, motion_memory: $("optMemory").checked }),
      });
      for (;;) {
        const s = await api(`/api/session/${S.sid}`);
        if (s.stage === "error") throw new Error(s.error);
        if (s.stage === "done") break;
        veil("Predicting motion", s.progress); await sleep(350);
      }
      veil("Loading results", 1);
      S.result = await api(`/api/session/${S.sid}/result`);
      veil(null);
      $("exportBtn").disabled = false;
      renderScene();
      seek(S.result.start || 0);
      toast("Done. Press play or click an object.");
    } catch (e) { veil(null); toast(e.message); }
  };
  $("exportBtn").onclick = () => {
    if (!S.result) return;
    toast("Rendering video. The download starts when it is ready.", 5000);
    window.location.href = `/api/session/${S.sid}/export?horizon=${S.horizon}`;
  };

  /* ------------------------------------------------ drawing */
  function rgba(hex, a) { const n = parseInt(hex.slice(1), 16); return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`; }
  function path(pts) { ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]); for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]); }
  function smoothPath(pts) {
    ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length - 1; i++) {
      const mx = (pts[i][0] + pts[i + 1][0]) / 2, my = (pts[i][1] + pts[i + 1][1]) / 2;
      ctx.quadraticCurveTo(pts[i][0], pts[i][1], mx, my);
    }
    const l = pts[pts.length - 1]; ctx.lineTo(l[0], l[1]);
  }
  function roundRect(x, y, w, h, r) {
    ctx.beginPath(); ctx.moveTo(x + r, y); ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
    ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
  }

  function draw() {
    if (!S.meta || canvas.hidden) return;
    const im = frameImg(S.frame);
    if (im.complete && im.naturalWidth) ctx.drawImage(im, 0, 0, canvas.width, canvas.height);
    const lw = canvas.width / 640;
    if (S.result && S.layers.memory) drawMemory(lw);
    const f = S.result && S.result.frames[S.frame];
    const k = Math.max(1, Math.round(S.horizon / (S.result ? S.result.options.step : 0.2)));
    let count = 0;
    if (f) {
      // draw focused object last so it sits on top
      const objs = [...f.objects].sort((a, b) => (a.id === S.focus) - (b.id === S.focus));
      for (const o of objs) { drawObject(o, k, lw); count++; }
    }
    drawSelections(lw);
    $("hud").textContent = `Frame ${S.frame + 1} of ${S.meta.frames}` + (S.result ? `, ${count} tracked` : "");
    updateInspector();
  }

  function drawObject(o, k, lw) {
    const L = S.layers, c = o.c, [bx, by, bw, bh] = o.box;
    const dim = S.focus != null && o.id !== S.focus;
    ctx.save(); ctx.globalAlpha = dim ? 0.3 : 1; ctx.lineCap = "round"; ctx.lineJoin = "round";
    const moving = o.fused && !o.still;
    const fused = moving ? [c, ...o.fused.slice(0, k)] : null;

    if (L.cone && moving) {
      const rad = o.radius.slice(0, k), left = [], right = [];
      for (let i = 1; i < fused.length; i++) {
        const dx = fused[i][0] - fused[i - 1][0], dy = fused[i][1] - fused[i - 1][1], n = Math.hypot(dx, dy) || 1;
        const nx = -dy / n, ny = dx / n, r = rad[i - 1];
        left.push([fused[i][0] + nx * r, fused[i][1] + ny * r]); right.push([fused[i][0] - nx * r, fused[i][1] - ny * r]);
      }
      const end = fused[fused.length - 1];
      const g = ctx.createLinearGradient(c[0], c[1], end[0], end[1]);
      g.addColorStop(0, rgba(COLORS.straight, 0.38)); g.addColorStop(1, rgba(COLORS.straight, 0.06));
      ctx.fillStyle = g; smoothPath([c, ...left, ...right.reverse(), c]); ctx.fill();
    }
    if (L.trail && o.trail && o.trail.length > 1) {
      const t = o.trail, n = t.length;
      for (let i = 0; i < n; i++) {
        ctx.fillStyle = `rgba(255,255,255,${0.15 + 0.7 * (i / n)})`;
        ctx.beginPath(); ctx.arc(t[i][0], t[i][1], (1.2 + 1.6 * (i / n)) * lw, 0, Math.PI * 2); ctx.fill();
      }
    }
    if (L.fan && moving) {
      for (const [name, pts] of Object.entries(o.hyps)) {
        const p = o.probs[name] || 0;
        ctx.strokeStyle = rgba(COLORS[name], 0.35 + 0.6 * p); ctx.lineWidth = (1 + 2.5 * p) * lw;
        ctx.setLineDash([4 * lw, 4 * lw]); smoothPath([c, ...pts.slice(0, k)]); ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    if (L.ghost && moving) {
      const g = fused[fused.length - 1];
      ctx.setLineDash([5 * lw, 4 * lw]); ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.lineWidth = 1.4 * lw;
      ctx.fillStyle = rgba(COLORS.turning, 0.16);
      roundRect(g[0] - bw / 2, g[1] - bh / 2, bw, bh, 6 * lw); ctx.fill(); ctx.stroke(); ctx.setLineDash([]);
    }
    if (L.fused && moving) {
      ctx.shadowColor = rgba(COLORS.straight, 0.8); ctx.shadowBlur = 8 * lw;
      ctx.strokeStyle = COLORS.straight; ctx.lineWidth = 3.2 * lw; smoothPath(fused); ctx.stroke();
      ctx.shadowBlur = 0;
      const a = fused[fused.length - 2], b = fused[fused.length - 1];
      const ang = Math.atan2(b[1] - a[1], b[0] - a[0]), s = 8 * lw;
      ctx.fillStyle = COLORS.straight; ctx.beginPath();
      ctx.moveTo(b[0] + Math.cos(ang) * s, b[1] + Math.sin(ang) * s);
      ctx.lineTo(b[0] + Math.cos(ang + 2.5) * s, b[1] + Math.sin(ang + 2.5) * s);
      ctx.lineTo(b[0] + Math.cos(ang - 2.5) * s, b[1] + Math.sin(ang - 2.5) * s); ctx.closePath(); ctx.fill();
    }
    // box
    const focused = o.id === S.focus;
    ctx.strokeStyle = o.coast ? COLORS.slowing : focused ? COLORS.straight : "rgba(255,255,255,.85)"; ctx.lineWidth = (focused ? 2.4 : 1.2) * lw;
    if (o.coast) ctx.setLineDash([6 * lw, 4 * lw]);
    roundRect(bx, by, bw, bh, 5 * lw); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.arc(c[0], c[1], 3.2 * lw, 0, Math.PI * 2); ctx.fill();
    if (L.labels) {
      const txt = `${o.id}  ${o.intent || "Learning motion"}`;
      ctx.font = `600 ${11 * lw}px -apple-system, BlinkMacSystemFont, Inter, sans-serif`;
      const tw = ctx.measureText(txt).width, ph = 18 * lw, px = bx, py = by - ph - 4 * lw;
      ctx.fillStyle = o.coast ? COLORS.slowing : focused ? COLORS.straight : "rgba(0,0,0,.6)"; roundRect(px, py, tw + 14 * lw, ph, ph / 2); ctx.fill();
      ctx.fillStyle = "#fff"; ctx.textBaseline = "middle"; ctx.fillText(txt, px + 7 * lw, py + ph / 2 + 0.5);
    }
    ctx.restore();
  }

  function drawMemory(lw) {
    const cell = S.result.memory_cell, g = S.result.memory;
    if (!g || !g.length) return;
    const maxc = Math.max(...g.map((q) => q[4]));
    ctx.save(); ctx.lineCap = "round";
    for (const [x, y, vx, vy, n] of g) {
      const a = 0.15 + 0.75 * Math.min(1, n / (0.35 * maxc)), m = Math.hypot(vx, vy) || 1, L = cell * 0.42;
      const ex = x + (vx / m) * L, ey = y + (vy / m) * L;
      ctx.fillStyle = rgba(COLORS.memory, a * 0.18); ctx.fillRect(x - cell / 2, y - cell / 2, cell, cell);
      ctx.strokeStyle = rgba(COLORS.memory, a); ctx.lineWidth = 1.6 * lw;
      ctx.beginPath(); ctx.moveTo(x - (vx / m) * L * 0.6, y - (vy / m) * L * 0.6); ctx.lineTo(ex, ey); ctx.stroke();
      const ang = Math.atan2(vy, vx), s = 4 * lw;
      ctx.beginPath(); ctx.moveTo(ex, ey); ctx.lineTo(ex - Math.cos(ang - 0.5) * s, ey - Math.sin(ang - 0.5) * s);
      ctx.moveTo(ex, ey); ctx.lineTo(ex - Math.cos(ang + 0.5) * s, ey - Math.sin(ang + 0.5) * s); ctx.stroke();
    }
    ctx.restore();
  }

  function drawSelections(lw) {
    if (S.mode !== "select") return;
    ctx.save(); ctx.lineWidth = 2 * lw;
    S.selections.forEach((s, i) => {
      const [x, y, w, h] = s.box, here = s.frame === S.frame;
      if (!here && S.result) return;
      ctx.globalAlpha = here ? 1 : 0.4;
      ctx.strokeStyle = COLORS.straight; ctx.fillStyle = rgba(COLORS.straight, 0.12);
      roundRect(x, y, w, h, 6 * lw); ctx.fill(); ctx.stroke();
      ctx.fillStyle = COLORS.straight; ctx.font = `600 ${11 * lw}px -apple-system, Inter, sans-serif`;
      ctx.fillText(`Object ${i + 1}`, x + 4 * lw, y - 6 * lw);
    });
    if (S.drag) {
      const d = S.drag; ctx.globalAlpha = 1; ctx.setLineDash([6 * lw, 4 * lw]); ctx.strokeStyle = "#fff";
      ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
    }
    ctx.restore();
  }

  /* ------------------------------------------------ inspector */
  (function ticks() {
    let h = "";
    for (let a = 0; a < 360; a += 30) {
      const r = (a * Math.PI) / 180, r1 = a % 90 ? 46 : 42;
      h += `<line x1="${60 + Math.sin(r) * r1}" y1="${60 - Math.cos(r) * r1}" x2="${60 + Math.sin(r) * 50}" y2="${60 - Math.cos(r) * 50}"/>`;
    }
    $("ticks").innerHTML = h;
  })();
  function updateInspector() {
    const f = S.result && S.result.frames[S.frame];
    const o = f && S.focus != null ? f.objects.find((q) => q.id === S.focus) : null;
    $("objEmpty").hidden = !!o; $("objBody").hidden = !o;
    if (!o) { $("objEmpty").textContent = S.result ? (S.focus != null ? `Object ${S.focus} is not visible in this frame.` : "Click an object in the video to inspect it.") : "Analyze a video, then click an object to inspect it."; return; }
    $("objId").textContent = `#${o.id}`;
    $("objIntent").textContent = o.intent || "Learning motion";
    $("objSpeed").textContent = o.speed != null ? Math.round(o.speed) : "-";
    $("objTurn").textContent = o.turn != null ? o.turn.toFixed(0) : "-";
    $("objHeading").textContent = o.heading != null ? Math.round((o.heading + 360) % 360) : "-";
    // screen heading: 0 deg = right; needle drawn pointing up, so rotate by heading + 90
    $("needle").style.transform = `rotate(${(o.heading || 0) + 90}deg)`;
    const probs = o.probs || {};
    $("probs").innerHTML = Object.keys(NAMES).filter((n) => n in probs || n !== "memory").map((n) => {
      const p = probs[n] || 0;
      return `<div class="prob"><span>${NAMES[n]}</span><span class="track"><i style="width:${(p * 100).toFixed(0)}%;--c:${COLORS[n]}"></i></span><span class="pct">${(p * 100).toFixed(0)}%</span></div>`;
    }).join("");
    const t = o.truth;
    if (t) {
      $("ringFg").style.strokeDashoffset = 163.4 * (1 - t.hit);
      $("ringTxt").textContent = `${Math.round(t.hit * 100)}%`;
      const better = t.cv_err > 0 ? Math.round((1 - t.err / t.cv_err) * 100) : 0;
      $("truthText").innerHTML = `<b>${Math.round(t.hit * 100)}%</b> of ${t.n} one-second predictions landed inside the cone. Average miss <b>${t.err.toFixed(0)} px</b>` +
        (better > 0 ? `, ${better}% closer than a straight-line guess.` : ".");
    } else {
      $("ringFg").style.strokeDashoffset = 163.4; $("ringTxt").textContent = "-";
      $("truthText").textContent = "Checking needs at least one second of tracking.";
    }
  }
  function renderScene() {
    const r = S.result;
    if (!r) { $("sceneKv").innerHTML = `<div class="placeholder">Run an analysis to see results.</div>`; return; }
    const s = r.summary, t = s.truth_check;
    const rows = [
      ["Frames analysed", s.processed_frames],
      ["Processing speed", `${s.fps_processing} fps`],
      ["Time per prediction", `${s.ms_per_prediction} ms`],
      ["Predictions made", s.predictions.toLocaleString()],
      ["Camera motion", `${s.camera_motion_px_mean} px/frame`],
    ];
    if (t) rows.push(["Objects checked", t.objects], ["Inside cone at 1 s", `${Math.round(t.inside_cone * 100)}%`],
      ["Average miss at 1 s", `${t.mean_error_px} px`], ["Straight-line miss", `${t.cv_mean_error_px} px`]);
    $("sceneKv").innerHTML = rows.map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join("");
  }

  window.addEventListener("resize", draw);
  loadSamples();
})();
