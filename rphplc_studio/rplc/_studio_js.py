"""
Template of the self-contained "inside the column" studio page used by :func:`viz.column_studio_html`.

Single HTML document: inline CSS + vanilla JS + canvas 2D.  **No external requests of any kind**
(no CDN, fonts, images or network calls).  All data arrive as one JSON block
(``<script type="application/json" id="studio-data">``) produced by ``viz``; every analyte name is
inserted into the DOM with ``textContent`` only (never ``innerHTML``), and the JSON itself is
escaped in ``viz`` so that no name can terminate the script element.

Model quantities drawn by the page (all precomputed in Python from ``engine.Simulation``):
band centre path x_i(t) (exact LSS migration), spatial band width sigma_x(x) (``band_profile``),
composition at column position x: phi_inlet(t - t0 x), retention k = 10**(log_kw - S phi) at the
band centre, and the synthesised chromatogram.  The picture is schematic in everything else
(particle size, bristle length and the outlet tube are not to scale).
"""

from __future__ import annotations

CSS = r"""
:root{--ink:#16222E;--body:#2C3A47;--muted:#52606D;--teal:#0F4C5C;--teal-deep:#0A3642;--tint:#EFF6F8;--tint-b:#C4DCE3;
--border:#DCE2E6;--border-s:#B6C2CA;--amber:#9A5B13;--amber-tint:#FDF8EF;--amber-b:#E8C991;--indigo:#2B4C7E;--red:#B42318;--bg:#FAFBF9;}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:#fff;color:var(--body);font:13px/1.4 Inter,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
-webkit-text-size-adjust:100%}
#app{display:grid;grid-template-columns:minmax(0,1fr) 272px;gap:10px;height:min(100vh,__HEIGHT__px);min-height:470px;padding:8px}
#main{display:flex;flex-direction:column;gap:6px;min-width:0;min-height:0}
#side{display:flex;flex-direction:column;gap:8px;min-width:0;min-height:0}
.card{background:#fff;border:1px solid var(--border);border-radius:10px}
#hint{display:flex;gap:10px;align-items:flex-start;background:var(--tint);border:1px solid var(--tint-b);border-radius:10px;padding:6px 10px;color:var(--teal-deep);font-size:12.5px}
#hint p{margin:0;flex:1}
#hint button{flex:none;font-size:12px;padding:2px 8px}
#colwrap{flex:0 0 auto;height:218px;position:relative;background:var(--bg);overflow:hidden}
#chromwrap{flex:1 1 150px;min-height:130px;position:relative;overflow:hidden}
canvas{display:block;width:100%;height:100%}
#tip{position:absolute;pointer-events:none;z-index:5;background:#fff;border:1px solid var(--border-s);border-radius:6px;padding:4px 8px;font-size:12px;
box-shadow:0 2px 8px rgba(17,24,39,.14);display:none;white-space:nowrap}
#controls{display:flex;flex-wrap:wrap;gap:6px 8px;align-items:center;padding:6px 8px}
button{font:inherit;color:var(--teal-deep);background:#fff;border:1px solid var(--border-s);border-radius:7px;padding:4px 10px;cursor:pointer;min-height:28px}
button:hover{background:var(--tint);border-color:var(--teal)}
button.primary{background:var(--teal);color:#fff;border-color:var(--teal);font-weight:600;min-width:64px}
button.primary:hover{background:var(--teal-deep)}
button:focus-visible,input:focus-visible{outline:3px solid #2B4C7E;outline-offset:2px}
label{color:var(--muted);font-size:12px}
output{display:inline-block;min-width:2.8em;color:var(--ink);font-variant-numeric:tabular-nums}
input[type=range]{accent-color:var(--teal);vertical-align:middle}
#spd{width:92px}
#scrubrow{display:flex;align-items:center;gap:8px;flex:1 1 100%}
#scrub{flex:1 1 auto;min-width:120px}
#readout{display:flex;flex-wrap:wrap;gap:4px 14px;padding:4px 10px;font-size:12px;color:var(--muted);font-variant-numeric:tabular-nums}
#readout b{color:var(--ink);font-weight:600}
#readout .amb b{color:var(--amber)}
#foot{font-size:11px;color:var(--muted);padding:0 2px}
#side h2{margin:0;font-size:12px;letter-spacing:.02em;text-transform:uppercase;color:var(--muted);font-weight:600;padding:8px 10px 0}
#list{flex:1 1 auto;min-height:90px;overflow:auto;padding:6px;display:flex;flex-direction:column;gap:4px}
.arow{display:grid;grid-template-columns:auto 1fr auto;gap:0 8px;align-items:center;text-align:left;width:100%;padding:4px 7px;border-radius:8px;min-height:40px}
.arow[aria-pressed=true]{border-color:var(--ink);box-shadow:inset 0 0 0 1px var(--ink);background:var(--tint)}
.arow .sw{grid-row:1/3;width:20px;height:20px;border-radius:50%;border:2px solid #fff;box-shadow:0 0 0 1px var(--border-s);font-size:10px;font-weight:700;
display:flex;align-items:center;justify-content:center}
.arow .nm{font-weight:600;color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.arow .tr{font-size:11.5px;color:var(--muted);font-variant-numeric:tabular-nums}
.arow .st{grid-column:2/4;font-size:11.5px;color:var(--muted);font-variant-numeric:tabular-nums}
.arow.gone{opacity:.62}
#why{flex:0 0 auto;max-height:48%;overflow:auto;padding:8px 10px;font-size:12.5px;color:var(--body);min-height:96px;background:var(--amber-tint);border-color:var(--amber-b)}
#why strong{color:var(--ink)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
noscript{display:block;padding:20px}
@media (max-width:760px){#app{grid-template-columns:1fr;height:auto}#side{max-height:420px}#list{max-height:200px}}
@media (prefers-reduced-motion:reduce){*{scroll-behavior:auto!important}}
"""

BODY = r"""
<div id="app">
 <div id="main">
  <div id="hint" role="note"><p><strong>First time here?</strong> Press <b>Play</b> (or drag the time slider). Each coloured band is one analyte; click a band or a name in the list to follow it.
  Darker teal means more organic solvent in the mobile phase. Early on every band sits at the column head (k is large); as the gradient front sweeps through, k falls and the bands are carried to the detector.</p>
  <button type="button" id="hintx" aria-label="Dismiss hint">Got it</button></div>
  <div id="colwrap" class="card"><canvas id="cv-col" role="img" aria-label="Cutaway of the column from inlet (left) to outlet (right) with the mobile-phase composition map and one coloured band per analyte"></canvas><div id="tip" role="presentation"></div></div>
  <div id="controls" class="card" role="group" aria-label="Playback controls">
   <button type="button" id="b-play" class="primary" aria-label="Play or pause (space)">Play</button>
   <button type="button" id="b-back" aria-label="Step back (left arrow)">Back</button>
   <button type="button" id="b-fwd" aria-label="Step forward (right arrow)">Forward</button>
   <button type="button" id="b-prev" aria-label="Jump to the previous elution">Previous elution</button>
   <button type="button" id="b-next" aria-label="Jump to the next elution">Next elution</button>
   <button type="button" id="b-reset" aria-label="Reset to the start (home)">Reset</button>
   <span><label for="spd">Speed</label> <input type="range" id="spd" min="0" max="4" step="1" value="1" aria-valuetext="1 times"><output id="spdv" for="spd">1x</output></span>
   <span><input type="checkbox" id="slow" checked> <label for="slow">Slow down near elution</label></span>
   <span><input type="checkbox" id="stretch"> <label for="stretch">Stretch colours to the column's current %B range</label></span>
   <div id="scrubrow"><label for="scrub">Time</label><input type="range" id="scrub" min="0" max="1000" step="1" value="0"><output id="tout" for="scrub">0.00 min</output></div>
  </div>
  <div id="readout" class="card" aria-live="off"></div>
  <div id="chromwrap" class="card"><canvas id="cv-chr" role="img" aria-label="Chromatogram building up with a moving time cursor and the gradient. Click or drag to set the time."></canvas></div>
  <div id="foot"></div>
 </div>
 <div id="side">
  <div class="card" style="display:flex;flex-direction:column;min-height:0;flex:1 1 auto"><h2 id="lh">Analytes (click to follow)</h2><div id="list" role="group" aria-labelledby="lh"></div></div>
  <div id="why" class="card" aria-live="polite"></div>
 </div>
</div>
<div id="sr" class="sr" aria-live="polite"></div>
<noscript>This interactive view needs JavaScript.</noscript>
"""

JS = r"""
(function () {
"use strict";
var D = JSON.parse(document.getElementById("studio-data").textContent);
var A = D.analytes || [], nA = A.length;
var T = D.T, t0 = D.t0, tD = D.tD;
var gT = D.grad.map(function (p) { return p[0]; }), gB = D.grad.map(function (p) { return p[1]; });
var pct0 = gB[0];
var BASE_RATE = T / 45.0;                  // simulated min per real second at 1x (whole run in 45 s)
var SPEEDS = [0.5, 1, 2, 4, 8];
var S = { t: clamp(D.init * T, 0, T), playing: false, speed: 1, slow: true, stretch: false, sel: -1, hover: -1, interacted: false, last: 0 };
var G = null, CV = {}, texCanvas = null, dirty = true;
var LUT = [];
var amax = 0;
for (var q = 0; q < nA; q++) { amax = Math.max(amax, A[q].amount || 0); }

function clamp(v, a, b) { return v < a ? a : (v > b ? b : v); }
function fin(v) { return v !== null && v !== undefined && isFinite(v); }
function f(v, d) { return fin(v) ? v.toFixed(d) : "-"; }
function fk(k) { if (!fin(k)) { return "-"; } if (k >= 1e5) { return k.toExponential(1); } if (k >= 100) { return k.toFixed(0); } if (k >= 10) { return k.toFixed(1); } return k.toFixed(2); }
function interp(xs, ys, x) {
  var n = xs.length;
  if (n === 0) { return 0; }
  if (x <= xs[0]) { return ys[0]; }
  if (x >= xs[n - 1]) { return ys[n - 1]; }
  var lo = 0, hi = n - 1;
  while (hi - lo > 1) { var mid = (lo + hi) >> 1; if (xs[mid] <= x) { lo = mid; } else { hi = mid; } }
  return ys[lo] + (x - xs[lo]) / (xs[hi] - xs[lo]) * (ys[hi] - ys[lo]);
}
function niceStep(span, n) {
  var raw = span / n, mag = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10)), m = [1, 2, 5, 10];
  for (var i = 0; i < m.length; i++) { if (raw <= m[i] * mag * 1.0001) { return m[i] * mag; } }
  return 10 * mag;
}
function rgba(hex, a) {
  var h = hex.replace("#", "");
  if (h.length === 3) { h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2]; }
  return "rgba(" + parseInt(h.substr(0, 2), 16) + "," + parseInt(h.substr(2, 2), 16) + "," + parseInt(h.substr(4, 2), 16) + "," + a + ")";
}
function lum(hex) {
  var h = hex.replace("#", "");
  return (0.2126 * parseInt(h.substr(0, 2), 16) + 0.7152 * parseInt(h.substr(2, 2), 16) + 0.0722 * parseInt(h.substr(4, 2), 16)) / 255;
}
function mulberry(seed) { return function () { seed |= 0; seed = seed + 0x6D2B79F5 | 0; var t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

/* ---------- model ---------- */
function pumpPct(t) { return interp(gT, gB, t); }
function inletPct(t) { return pumpPct(t - tD); }
function pctAt(x, t) { return inletPct(t - t0 * x); }           // composition at column position x (0..1)
function phiOf(p) { return D.phiA + (D.phiB - D.phiA) * p / 100.0; }
function kAt(a, pct) { return Math.pow(10, a.logkw - a.S * phiOf(pct)); }
function centre(a, t) {                                         // extended coordinate: >1 means in the outlet tube
  var n = a.pt.length;
  if (t <= a.pt[0]) { return 0; }
  if (t >= a.pt[n - 1]) { return a.eluted ? 1 + (t - a.tR) / t0 : a.px[n - 1]; }
  return interp(a.pt, a.px, t);
}
function sigx(a, x) {                                           // spatial sigma, fraction of column length
  var n = a.sx.length, xs0 = 0.5 / n;
  if (x <= xs0) { return a.sx[0] * Math.sqrt(Math.max(x, 0) / xs0); }
  if (x >= 1 - xs0) { return a.sx[n - 1]; }
  var u = x * n - 0.5, j = Math.floor(u);
  return a.sx[j] + (u - j) * (a.sx[j + 1] - a.sx[j]);
}
function signalAt(t) { return interp(D.chrom.t, D.chrom.y, t); }
function slowFactor(t) {
  var fct = 1;
  for (var i = 0; i < nA; i++) {
    var a = A[i];
    if (!a.eluted || a.void) { continue; }
    var z = (t - a.tR) / (4 * Math.max(a.sig_t, 1e-4));
    fct = Math.min(fct, 0.08 + 0.92 * (1 - Math.exp(-z * z)));
  }
  return fct;
}
for (var q2 = 0; q2 < nA; q2++) { A[q2].hfrac = 0.30 + 0.60 * Math.sqrt(amax > 0 ? (A[q2].amount || 0) / amax : 1); }

/* colour lookup for the organic content map */
(function () {
  var stops = [[0, [196, 224, 232]], [0.4, [92, 162, 178]], [0.75, [15, 76, 92]], [1, [8, 48, 60]]];
  for (var i = 0; i < 256; i++) {
    var u = i / 255, s = 0;
    while (s < stops.length - 2 && u > stops[s + 1][0]) { s++; }
    var a = stops[s], b = stops[s + 1], w = clamp((u - a[0]) / (b[0] - a[0]), 0, 1), c = [];
    for (var k = 0; k < 3; k++) { c.push(Math.round(a[1][k] + w * (b[1][k] - a[1][k]))); }
    LUT.push("rgb(" + c.join(",") + ")");
  }
})();
var PLO = D.pct_lo, PHI = D.pct_hi;
var cLo = PLO, cHi = PHI;                                      // colour range currently mapped to the LUT (%B)
function lutIdx(p) { return Math.round(clamp((p - cLo) / Math.max(cHi - cLo, 1e-6), 0, 1) * 255); }
function setColourRange(t) {
  cLo = PLO; cHi = PHI;
  if (!S.stretch) { return; }
  var lo = 1e9, hi = -1e9, n = 40;
  for (var i = 0; i <= n; i++) { var p = pctAt(i / n, t); lo = Math.min(lo, p); hi = Math.max(hi, p); }
  if (hi - lo < 2) { var m = (hi + lo) / 2; lo = m - 1; hi = m + 1; }
  cLo = lo; cHi = hi;
}

/* ---------- canvas set-up ---------- */
function setupCanvas(c) {
  var r = c.parentNode.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  var w = Math.max(200, Math.floor(r.width)), h = Math.max(80, Math.floor(r.height));
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  var g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { c: c, g: g, w: w, h: h, dpr: dpr };
}
function buildTexture(w, h, dpr) {
  var c = document.createElement("canvas");
  c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
  var g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  var rnd = mulberry(20240611), r = clamp(h / 8.6, 5, 9.5), dx = r * 1.82, dy = r * 1.58, row = 0;
  for (var y = r * 0.7; y < h + r; y += dy, row++) {
    for (var x = (row % 2 ? dx / 2 : 0) - r * 0.4; x < w + r; x += dx) {
      var px = x + (rnd() - 0.5) * r * 0.3, py = y + (rnd() - 0.5) * r * 0.3, rad = r * (0.9 + rnd() * 0.12), k, a;
      g.beginPath(); g.arc(px, py, rad, 0, 6.2832); g.fillStyle = "rgba(255,255,255,0.16)"; g.fill();
      g.lineWidth = 0.9; g.strokeStyle = "rgba(20,45,56,0.34)"; g.stroke();
      g.fillStyle = "rgba(20,50,60,0.20)";
      for (k = 0; k < 4; k++) { a = rnd() * 6.2832; var d = rnd() * rad * 0.55; g.beginPath(); g.arc(px + Math.cos(a) * d, py + Math.sin(a) * d, rad * 0.11, 0, 6.2832); g.fill(); }
      g.strokeStyle = "rgba(10,54,66,0.55)"; g.lineWidth = 0.8;           // bonded-phase bristles (schematic)
      for (k = 0; k < 9; k++) {
        a = (k + rnd() * 0.6) / 9 * 6.2832; var r1 = rad + 2.6 + rnd() * 1.8;
        g.beginPath(); g.moveTo(px + Math.cos(a) * rad, py + Math.sin(a) * rad); g.lineTo(px + Math.cos(a + 0.18) * r1, py + Math.sin(a + 0.18) * r1); g.stroke();
      }
    }
  }
  return c;
}
function layout() {
  CV.col = setupCanvas(document.getElementById("cv-col"));
  CV.chr = setupCanvas(document.getElementById("cv-chr"));
  var w = CV.col.w, h = CV.col.h, bx0 = 42, padR = 8;
  var bedW = Math.max(160, (w - bx0 - padR) / 1.30), by0 = 56, bedH = clamp(h - 56 - 54, 54, 100);
  G = { W: w, H: h, bx0: bx0, bedW: bedW, bx1: bx0 + bedW, by0: by0, bedH: bedH, by1: by0 + bedH };
  G.tubeY = by0 + bedH / 2;
  G.cx0 = G.bx1 + 0.09 * bedW; G.cx1 = G.bx1 + 0.19 * bedW;
  texCanvas = buildTexture(bedW, bedH, CV.col.dpr);
  dirty = true;
}

/* ---------- column drawing ---------- */
function rrect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.lineTo(x + w - r, y); g.quadraticCurveTo(x + w, y, x + w, y + r); g.lineTo(x + w, y + h - r);
  g.quadraticCurveTo(x + w, y + h, x + w - r, y + h); g.lineTo(x + r, y + h); g.quadraticCurveTo(x, y + h, x, y + h - r); g.lineTo(x, y + r);
  g.quadraticCurveTo(x, y, x + r, y); g.closePath();
}
function gaussGrad(g, cx, sp, col, aMax) {
  var gr = g.createLinearGradient(cx - 3 * sp, 0, cx + 3 * sp, 0);
  for (var i = 0; i <= 8; i++) { var u = -3 + i * 0.75; gr.addColorStop(i / 8, rgba(col, aMax * Math.exp(-0.5 * u * u))); }
  return gr;
}
function drawColumn(t) {
  var g = CV.col.g, W = G.W, H = G.H, i, x;
  g.clearRect(0, 0, W, H);
  g.font = "11px Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"; g.textBaseline = "alphabetic";
  // casing, fittings
  g.fillStyle = "#D7DEE3"; rrect(g, G.bx0 - 7, G.by0 - 7, G.bedW + 14, G.bedH + 14, 8); g.fill();
  g.strokeStyle = "#8795A1"; g.lineWidth = 1.2; g.stroke();
  g.fillStyle = "#B6C2CA"; g.fillRect(G.bx0 - 17, G.tubeY - 6, 11, 12); g.fillRect(G.bx1 + 6, G.tubeY - 6, 8, 12);
  // composition colour map
  g.save(); g.beginPath(); g.rect(G.bx0, G.by0, G.bedW, G.bedH); g.clip();
  setColourRange(t);
  var ns = Math.ceil(G.bedW / 3), sw = G.bedW / ns;
  for (i = 0; i < ns; i++) { g.fillStyle = LUT[lutIdx(pctAt((i + 0.5) / ns, t))]; g.fillRect(G.bx0 + i * sw, G.by0, sw + 0.8, G.bedH); }
  g.drawImage(texCanvas, G.bx0, G.by0, G.bedW, G.bedH);
  // gradient front (first deviation from the initial composition, moving at the mobile-phase speed)
  var xf = (t - tD - D.ramp_start) / t0, frontX = -1;
  if (xf > 0 && xf < 1) {
    var fx = G.bx0 + xf * G.bedW;
    g.setLineDash([4, 3]); g.strokeStyle = "rgba(255,255,255,0.95)"; g.lineWidth = 1.5; g.beginPath(); g.moveTo(fx, G.by0); g.lineTo(fx, G.by1); g.stroke(); g.setLineDash([]);
    frontX = fx;
  }
  // bands (selected last)
  var idx = [], k;
  for (k = 0; k < nA; k++) { if (k !== S.sel) { idx.push(k); } }
  if (S.sel >= 0) { idx.push(S.sel); }
  for (k = 0; k < idx.length; k++) {
    i = idx[k];
    var a = A[i], X = centre(a, t), sp = Math.max(3, sigx(a, Math.min(X, 1)) * G.bedW), cx = G.bx0 + X * G.bedW;
    if (cx - 4 * sp > G.bx1 || cx + 4 * sp < G.bx0) { continue; }
    var dim = S.sel >= 0 && S.sel !== i, hgt = a.hfrac * G.bedH * 0.92, y1 = G.by1 - 2;
    g.fillStyle = gaussGrad(g, cx, sp, a.color, dim ? 0.10 : 0.26); g.fillRect(cx - 3 * sp, G.by0, 6 * sp, G.bedH);
    g.beginPath(); g.moveTo(cx - 3.2 * sp, y1);
    for (x = -3.2 * sp; x <= 3.2 * sp + 0.01; x += Math.max(1, sp / 4)) { g.lineTo(cx + x, y1 - hgt * Math.exp(-0.5 * x * x / (sp * sp))); }
    g.lineTo(cx + 3.2 * sp, y1); g.closePath();
    g.fillStyle = rgba(a.color, dim ? 0.30 : 0.88); g.fill();
    g.lineWidth = S.sel === i ? 2.4 : 1.3; g.strokeStyle = dim ? "rgba(255,255,255,0.45)" : "#FFFFFF"; g.stroke();
    if (S.sel === i) { g.setLineDash([2, 3]); g.strokeStyle = "rgba(255,255,255,0.9)"; g.lineWidth = 1; g.beginPath(); g.moveTo(cx, G.by0); g.lineTo(cx, G.by1); g.stroke(); g.setLineDash([]); }
  }
  g.restore();
  if (frontX >= 0) {
    var lw = g.measureText("gradient front").width + 8, lx = clamp(frontX + 4, G.bx0 + 2, G.bx1 - lw - 2);
    g.fillStyle = "rgba(255,255,255,0.88)"; g.fillRect(lx, G.by0 + 3, lw, 15); g.fillStyle = "#16222E"; g.textAlign = "left"; g.fillText("gradient front", lx + 4, G.by0 + 14);
  }
  // outlet tube + flow cell + waste arrow
  g.fillStyle = "#B6C2CA"; g.fillRect(G.bx1 + 14, G.tubeY - 3, G.cx0 - G.bx1 - 14, 6);
  g.fillRect(G.cx1, G.tubeY - 3, G.W - G.cx1 - 22, 6);
  var cw = G.cx1 - G.cx0, chh = Math.min(G.bedH * 0.8, 70), cyy = G.tubeY - chh / 2;
  g.fillStyle = "#FFFFFF"; rrect(g, G.cx0, cyy, cw, chh, 6); g.fill(); g.strokeStyle = "#8795A1"; g.lineWidth = 1.2; g.stroke();
  g.save(); g.beginPath(); g.rect(G.bx1 + 14, G.tubeY - 3, G.cx1 - G.bx1 - 14, 6); g.clip();           // band glow inside the tube
  for (i = 0; i < nA; i++) {
    var b = A[i]; if (!b.eluted) { continue; }
    var Xb = centre(b, t); if (Xb <= 0.97) { continue; }
    var spb = Math.max(3, sigx(b, 1) * G.bedW), cb = G.bx0 + Xb * G.bedW;
    if (cb - 3 * spb > G.cx1) { continue; }
    g.fillStyle = gaussGrad(g, cb, spb, b.color, 1.0); g.fillRect(cb - 3 * spb, G.tubeY - 3, 6 * spb, 6);
  }
  g.restore();
  var sg = signalAt(t) / Math.max(D.ymax, 1e-9), near = -1, nd = 1e9;      // detector cell reading
  for (i = 0; i < nA; i++) { if (A[i].eluted && Math.abs(t - A[i].tR) < nd) { nd = Math.abs(t - A[i].tR); near = i; } }
  var cc = (near >= 0 && nd < 5 * A[near].sig_t) ? A[near].color : "#0F4C5C";
  g.fillStyle = rgba(cc, 0.85); var bh = clamp(sg, 0, 1) * (chh - 8); g.fillRect(G.cx0 + 5, cyy + chh - 4 - bh, cw - 10, bh);
  g.fillStyle = "#52606D"; g.textAlign = "center"; g.fillText("UV " + f(D.detect_nm, 0) + " nm", (G.cx0 + G.cx1) / 2, cyy - 5);
  g.fillText("waste", G.W - 18, G.tubeY - 9);
  g.strokeStyle = "#8795A1"; g.lineWidth = 1.4; g.beginPath(); g.moveTo(G.W - 26, G.tubeY); g.lineTo(G.W - 8, G.tubeY); g.moveTo(G.W - 13, G.tubeY - 4); g.lineTo(G.W - 8, G.tubeY); g.lineTo(G.W - 13, G.tubeY + 4); g.stroke();
  g.beginPath(); g.moveTo(8, G.tubeY); g.lineTo(G.bx0 - 20, G.tubeY); g.moveTo(G.bx0 - 25, G.tubeY - 4); g.lineTo(G.bx0 - 20, G.tubeY); g.lineTo(G.bx0 - 25, G.tubeY + 4); g.stroke();
  g.fillStyle = "#52606D"; g.textAlign = "left"; g.fillText("from pump", 4, G.tubeY - 9);
  // scale ruler (mm) and colour bar
  var ry = G.by1 + 15; g.strokeStyle = "#8795A1"; g.lineWidth = 1; g.fillStyle = "#52606D"; g.textAlign = "center";
  g.beginPath(); g.moveTo(G.bx0, ry); g.lineTo(G.bx1, ry); g.stroke();
  for (i = 0; i <= 4; i++) { var rx = G.bx0 + G.bedW * i / 4; g.beginPath(); g.moveTo(rx, ry - 3); g.lineTo(rx, ry + 3); g.stroke(); g.fillText(i === 0 ? "0 mm (inlet)" : (i === 4 ? f(D.col.L_mm, 0) + " mm (outlet)" : f(D.col.L_mm * i / 4, 0)), i === 0 ? rx + 28 : (i === 4 ? rx - 34 : rx), ry + 14); }
  var cby = G.by1 + 36, cbw = Math.min(180, G.bedW * 0.4);
  for (i = 0; i < 60; i++) { g.fillStyle = LUT[Math.round(i / 59 * 255)]; g.fillRect(G.bx0 + i * cbw / 60, cby, cbw / 60 + 0.6, 8); }
  g.strokeStyle = "#8795A1"; g.strokeRect(G.bx0, cby, cbw, 8);
  g.fillStyle = "#2C3A47"; g.textAlign = "left";
  g.fillText(f(cLo, 1) + " to " + f(cHi, 1) + " %B", G.bx0 + cbw + 6, cby + 8);
  g.fillText(S.stretch ? "stretched to the range now in the column" : "colour = %B in the column (whole gradient)", G.bx0 + cbw + 118, cby + 8);
  // number badges above the column: spread horizontally so they never overlap, leader lines to the true position
  var vis = [], n2;
  for (i = 0; i < nA; i++) { var X2 = centre(A[i], t); if (X2 > -0.01 && X2 < 1.0) { vis.push({ i: i, x: G.bx0 + X2 * G.bedW }); } }
  vis.sort(function (p, q3) { return p.x - q3.x; });
  n2 = vis.length;
  var gap = 18, pos = vis.map(function (v) { return v.x; }), yy = 24, lim = G.bx1 + 0.05 * G.bedW;
  for (k = 1; k < n2; k++) { pos[k] = Math.max(pos[k], pos[k - 1] + gap); }
  if (n2 > 0 && pos[n2 - 1] > lim) { pos[n2 - 1] = lim; for (k = n2 - 2; k >= 0; k--) { pos[k] = Math.min(pos[k], pos[k + 1] - gap); } }
  for (k = 0; k < n2; k++) {
    var ii = vis[k].i, aa = A[ii], bx = vis[k].x, px2 = pos[k];
    if (n2 > 20 && S.sel !== ii && S.hover !== ii) {
      g.fillStyle = aa.color; g.beginPath(); g.moveTo(bx, G.by0 - 4); g.lineTo(bx - 4, G.by0 - 11); g.lineTo(bx + 4, G.by0 - 11); g.closePath(); g.fill(); continue;
    }
    var sel2 = S.sel === ii || S.hover === ii;
    g.strokeStyle = rgba(aa.color, 0.85); g.lineWidth = sel2 ? 2 : 1; g.beginPath(); g.moveTo(px2, yy + 8); g.lineTo(bx, G.by0 - 3); g.stroke();
    g.fillStyle = aa.color; g.beginPath(); g.arc(px2, yy, sel2 ? 9 : 8, 0, 6.2832); g.fill(); g.lineWidth = 1.5; g.strokeStyle = "#fff"; g.stroke();
    g.fillStyle = lum(aa.color) > 0.62 ? "#111827" : "#FFFFFF"; g.textAlign = "center"; g.fillText(String(aa.num), px2, yy + 3.5);
    if (sel2) {
      var tw = g.measureText(aa.name).width, nx = clamp(px2 - tw / 2, 2, G.W - tw - 2);
      g.fillStyle = "#16222E"; g.textAlign = "left"; g.fillText(aa.name, nx, 9);
    }
  }
}

/* ---------- chromatogram drawing ---------- */
function chrGeom() { var c = CV.chr; return { L: 48, R: 44, T: 10, B: 28, w: c.w, h: c.h, pw: c.w - 48 - 44, ph: c.h - 10 - 28 }; }
function drawChrom(t) {
  var g = CV.chr.g, P = chrGeom(), i, j;
  g.clearRect(0, 0, P.w, P.h);
  g.font = "11px Inter, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";
  var X = function (tt) { return P.L + tt / T * P.pw; }, Y = function (v) { return P.T + P.ph - v / D.ymax * P.ph; }, Yb = function (b) { return P.T + P.ph - b / 100 * P.ph; };
  g.lineWidth = 1; g.fillStyle = "#52606D"; g.strokeStyle = "#EEF1F3";
  var sx = niceStep(T, 7), sy = niceStep(D.ymax, 3);
  g.textAlign = "center";
  for (var tt = 0; tt <= T + 1e-9; tt += sx) { g.beginPath(); g.moveTo(X(tt), P.T); g.lineTo(X(tt), P.T + P.ph); g.stroke(); g.fillText(f(tt, sx < 1 ? 1 : 0), X(tt), P.T + P.ph + 14); }
  g.textAlign = "right";
  for (var vv = 0; vv <= D.ymax + 1e-9; vv += sy) { g.beginPath(); g.moveTo(P.L, Y(vv)); g.lineTo(P.L + P.pw, Y(vv)); g.stroke(); g.fillText(f(vv, sy < 1 ? 1 : 0), P.L - 5, Y(vv) + 4); }
  g.fillStyle = "#52606D"; g.textAlign = "center"; g.fillText("Time (min)", P.L + P.pw / 2, P.h - 3);
  g.save(); g.translate(11, P.T + P.ph / 2); g.rotate(-Math.PI / 2); g.fillText("Signal (mAU)", 0, 0); g.restore();
  g.fillStyle = "#9A5B13"; g.textAlign = "left";
  for (var bb = 0; bb <= 100; bb += 25) { g.fillText(String(bb), P.L + P.pw + 6, Yb(bb) + 4); }
  g.save(); g.translate(P.w - 6, P.T + P.ph / 2); g.rotate(Math.PI / 2); g.textAlign = "center"; g.fillText("%B", 0, 0); g.restore();
  g.strokeStyle = "#B6C2CA"; g.strokeRect(P.L, P.T, P.pw, P.ph);
  // gradient: pump (dashed) and composition arriving at the detector (solid)
  var N = 160;
  g.lineWidth = 1.2; g.strokeStyle = "rgba(154,91,19,0.55)"; g.setLineDash([4, 3]); g.beginPath();
  for (i = 0; i <= N; i++) { var t1 = T * i / N; if (i === 0) { g.moveTo(X(t1), Yb(pumpPct(t1))); } else { g.lineTo(X(t1), Yb(pumpPct(t1))); } }
  g.stroke(); g.setLineDash([]); g.lineWidth = 1.8; g.strokeStyle = "#9A5B13"; g.beginPath();
  for (i = 0; i <= N; i++) { var t2 = T * i / N; var yb2 = Yb(inletPct(t2 - t0)); if (i === 0) { g.moveTo(X(t2), yb2); } else { g.lineTo(X(t2), yb2); } }
  g.stroke();
  g.fillStyle = "#9A5B13"; g.textAlign = "left"; g.fillText("%B at outlet (solid) and pump (dashed)", P.L + 6, P.T + 12);
  // t0 marker
  g.strokeStyle = "#8795A1"; g.setLineDash([2, 3]); g.beginPath(); g.moveTo(X(t0), P.T); g.lineTo(X(t0), P.T + P.ph); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#52606D"; g.textAlign = "left"; g.fillText("t0", X(t0) + 3, P.T + P.ph - 4);
  // ghost trace
  var ct = D.chrom.t, cy = D.chrom.y, n = ct.length;
  g.lineWidth = 1.2; g.strokeStyle = "rgba(15,76,92,0.30)"; g.beginPath();
  for (i = 0; i < n; i++) { if (i === 0) { g.moveTo(X(ct[i]), Y(cy[i])); } else { g.lineTo(X(ct[i]), Y(cy[i])); } }
  g.stroke();
  // coloured peak areas up to the cursor
  for (j = 0; j < nA; j++) {
    var a = A[j]; if (!a.eluted || a.void) { continue; }
    var ta = a.tR - 3.5 * a.sig_g, tb = a.tR + 3.5 * a.sig_g + 4 * a.tau;
    if (t < ta) { continue; }
    var te = Math.min(tb, t), started = false;
    g.beginPath();
    for (i = 0; i < n; i++) {
      if (ct[i] < ta) { continue; }
      if (ct[i] > te) { break; }
      if (!started) { g.moveTo(X(ct[i]), Y(0)); started = true; }
      g.lineTo(X(ct[i]), Y(cy[i]));
    }
    if (started) { g.lineTo(X(te), Y(signalAt(te))); g.lineTo(X(te), Y(0)); g.closePath(); g.fillStyle = rgba(a.color, S.sel >= 0 && S.sel !== j ? 0.25 : 0.62); g.fill(); }
  }
  // elapsed trace
  g.lineWidth = 1.9; g.strokeStyle = "#0F4C5C"; g.beginPath();
  for (i = 0; i < n && ct[i] <= t; i++) { if (i === 0) { g.moveTo(X(ct[i]), Y(cy[i])); } else { g.lineTo(X(ct[i]), Y(cy[i])); } }
  g.lineTo(X(t), Y(signalAt(t))); g.stroke();
  // apex badges
  for (j = 0; j < nA; j++) {
    var b = A[j]; if (!b.eluted || b.void) { continue; }
    var past = t >= b.tR, selb = S.sel === j; if (!past && !selb) { continue; }
    var bx = X(b.tR), by = Y(signalAt(b.tR)) - 11;
    g.fillStyle = past ? b.color : "rgba(255,255,255,0.9)"; g.strokeStyle = b.color; g.lineWidth = selb ? 2.2 : 1.4;
    g.beginPath(); g.arc(bx, by, selb ? 8 : 7, 0, 6.2832); g.fill(); g.stroke();
    g.fillStyle = past ? (lum(b.color) > 0.62 ? "#111827" : "#FFFFFF") : "#16222E"; g.textAlign = "center"; g.fillText(String(b.num), bx, by + 3.5);
    if (selb) { g.fillStyle = "#16222E"; g.textAlign = bx > P.L + P.pw - 120 ? "right" : "left"; g.fillText(b.name + " (tR " + f(b.tR, 2) + " min)", bx + (bx > P.L + P.pw - 120 ? -12 : 12), by + 4); }
  }
  // cursor
  g.strokeStyle = "#16222E"; g.lineWidth = 1.3; g.beginPath(); g.moveTo(X(t), P.T); g.lineTo(X(t), P.T + P.ph); g.stroke();
  g.fillStyle = "#16222E"; g.beginPath(); g.arc(X(t), Y(signalAt(t)), 3.5, 0, 6.2832); g.fill();
}

/* ---------- readout, legend, explanation ---------- */
var rows = [], order = D.order;
function buildList() {
  var list = document.getElementById("list"); list.textContent = "";
  order.forEach(function (i) {
    var a = A[i], b = document.createElement("button");
    b.type = "button"; b.className = "arow"; b.setAttribute("aria-pressed", "false"); b.dataset.i = String(i);
    var sw = document.createElement("span"); sw.className = "sw"; sw.style.background = a.color; sw.style.color = lum(a.color) > 0.62 ? "#111827" : "#FFFFFF"; sw.textContent = String(a.num);
    var nm = document.createElement("span"); nm.className = "nm"; nm.textContent = a.name; nm.title = a.name;
    var tr = document.createElement("span"); tr.className = "tr"; tr.textContent = a.void ? "void marker" : (a.eluted ? "tR " + f(a.tR, 2) : "retained");
    var st = document.createElement("span"); st.className = "st";
    b.appendChild(sw); b.appendChild(nm); b.appendChild(tr); b.appendChild(st);
    b.addEventListener("click", function () { select(S.sel === i ? -1 : i); });
    list.appendChild(b); rows[i] = { b: b, st: st, last: "" };
  });
}
function select(i) {
  S.sel = i; S.interacted = true; hideHint(); dirty = true;
  rows.forEach(function (r, k) { if (r) { r.b.setAttribute("aria-pressed", k === i ? "true" : "false"); } });
  document.getElementById("sr").textContent = i >= 0 ? "Following " + A[i].name : "No analyte selected";
  draw();
}
function whyText(t) {
  var why = document.getElementById("why"); why.textContent = "";
  function add(tag, txt) { var e = document.createElement(tag); e.textContent = txt; why.appendChild(e); return e; }
  if (S.sel < 0) {
    add("strong", "Why do bands move?");
    add("div", "Pick an analyte. A band moves at 1/(1+k) of the mobile-phase speed, where k = (amount on the C18 phase)/(amount in the mobile phase). Raising %B lowers k, so the band is swept along.");
    return;
  }
  var a = A[S.sel], X = centre(a, t), s1;
  add("strong", a.num + ". " + a.name);
  if (a.void) { s1 = "An unretained marker (k about 0): it moves with the mobile phase and elutes at t0 = " + f(t0, 2) + " min, whatever the %B."; }
  else if (a.eluted && X >= 1) { s1 = "Has left the column: it eluted at tR = " + f(a.tR, 2) + " min when the mobile phase reached " + f(a.pct_e, 1) + " %B, where k had fallen to " + fk(a.ke) + "."; }
  else {
    var p = pctAt(clamp(X, 0, 1), t), k = kAt(a, p), v = 1 / (1 + k);
    if (k >= 20) { s1 = "k = " + fk(k) + " at " + f(p, 0) + " %B: it spends about " + f(100 * (1 - v), 1) + " % of its time stuck to the C18 phase, so the band moves at only " + f(100 * v, 1) + " % of the mobile-phase speed. It stays near the head until rising %B lowers k."; }
    else if (k >= 3) { s1 = "k = " + fk(k) + " (" + fk(a.k0) + " at the start). The mobile phase at the band is now " + f(p, 0) + " %B (" + f(pct0, 0) + " %B at the start), so the band moves at " + f(100 * v, 1) + " % of the mobile-phase speed and keeps speeding up as %B rises (log k falls by S = " + f(a.S, 1) + " per unit organic fraction)."; }
    else { s1 = "k = " + fk(k) + ": the %B at the band (" + f(p, 0) + ") is now high enough that it is mostly in the mobile phase; it is swept along at " + f(100 * v, 1) + " % of the flow speed" + (a.eluted ? " and reaches the detector at tR = " + f(a.tR, 2) + " min." : "."); }
  }
  add("div", s1);
  if (!a.eluted && !a.void) { var w = add("div", "This analyte does not elute within the run (predicted tR " + (fin(a.tR) && a.tR < 1e4 ? f(a.tR, 1) + " min" : "far beyond the run") + "): it needs a stronger or longer gradient.\u00a0"); w.style.color = "#B42318"; }
}
function updateReadout(t) {
  var el = document.getElementById("readout"), html = "";
  var s = [["t", f(t, 2) + " min"], ["Pump", f(pumpPct(t), 1) + " %B"], ["Column inlet", f(inletPct(t), 1) + " %B"], ["Column outlet", f(inletPct(t - t0), 1) + " %B"]];
  var key = s.map(function (p) { return p[1]; }).join("|");
  if (el.dataset.key === key) { return; }
  el.dataset.key = key; el.textContent = "";
  s.forEach(function (p, i) { var sp = document.createElement("span"); if (i > 1) { sp.className = "amb"; } sp.appendChild(document.createTextNode(p[0] + " ")); var b = document.createElement("b"); b.textContent = p[1]; sp.appendChild(b); el.appendChild(sp); });
  var lt = document.createElement("span"); lt.textContent = "(inlet lags pump by t_D = " + f(tD, 2) + " min; outlet lags inlet by t0 = " + f(t0, 2) + " min)"; el.appendChild(lt);
}
function updateList(t) {
  for (var i = 0; i < nA; i++) {
    var a = A[i], r = rows[i], X = centre(a, t), txt;
    if (!r) { continue; }
    if (a.void) { txt = X >= 1 ? "eluted" : "k about 0"; }
    else if (X >= 1 && a.eluted) { txt = "eluted from the column"; }
    else { var p = pctAt(clamp(X, 0, 1), t); txt = "k " + fk(kAt(a, p)) + "  |  " + f(p, 0) + " %B at band"; }
    if (txt !== r.last) { r.st.textContent = txt; r.last = txt; }
    r.b.classList.toggle("gone", X >= 1 && a.eluted);
  }
}
function updateScrub(t) {
  var sc = document.getElementById("scrub"); sc.value = String(Math.round(t / T * 1000));
  sc.setAttribute("aria-valuetext", "t = " + f(t, 2) + " min, pump " + f(pumpPct(t), 1) + " percent B");
  document.getElementById("tout").textContent = f(t, 2) + " min";
}

/* ---------- control flow ---------- */
function draw() {
  if (!G) { return; }
  drawColumn(S.t); drawChrom(S.t); updateReadout(S.t); updateList(S.t); updateScrub(S.t); whyText(S.t);
  document.getElementById("b-play").textContent = S.playing ? "Pause" : (S.t >= T - 1e-9 ? "Replay" : "Play");
  dirty = false;
}
function setT(t) { S.t = clamp(t, 0, T); if (!S.playing) { draw(); } else { dirty = true; } }
function hideHint() { var h = document.getElementById("hint"); if (h && h.style.display !== "none") { h.style.display = "none"; resizeAll(); } }
function frame(now) {
  if (!S.playing) { return; }
  var dt = Math.min(0.1, Math.max(0, (now - S.last) / 1000)); S.last = now;
  S.t += BASE_RATE * SPEEDS[S.speed] * (S.slow ? slowFactor(S.t) : 1) * dt;
  if (S.t >= T) { S.t = T; S.playing = false; document.getElementById("sr").textContent = "Run complete"; }
  draw();
  if (S.playing) { requestAnimationFrame(frame); }
}
function play() {
  if (S.playing) { S.playing = false; draw(); return; }
  if (S.t >= T - 1e-9) { S.t = 0; }
  S.playing = true; S.last = performance.now(); S.interacted = true; hideHint(); requestAnimationFrame(frame);
}
function jump(dir) {
  var best = null, i;
  for (i = 0; i < nA; i++) { var a = A[i]; if (!a.eluted || a.void) { continue; } if (dir > 0 ? a.tR > S.t + 1e-3 : a.tR < S.t - 1e-3) { if (best === null || (dir > 0 ? a.tR < best : a.tR > best)) { best = a.tR; } } }
  if (best === null) { best = dir > 0 ? T : 0; }
  S.interacted = true; hideHint(); setT(best);
}
function step(dir) { S.interacted = true; hideHint(); setT(S.t + dir * T / 120); }
function resizeAll() { layout(); draw(); }

function bind() {
  document.getElementById("b-play").addEventListener("click", play);
  document.getElementById("b-back").addEventListener("click", function () { step(-1); });
  document.getElementById("b-fwd").addEventListener("click", function () { step(1); });
  document.getElementById("b-prev").addEventListener("click", function () { jump(-1); });
  document.getElementById("b-next").addEventListener("click", function () { jump(1); });
  document.getElementById("b-reset").addEventListener("click", function () { S.playing = false; setT(0); draw(); });
  document.getElementById("hintx").addEventListener("click", hideHint);
  var spd = document.getElementById("spd");
  spd.addEventListener("input", function () { S.speed = parseInt(spd.value, 10); var v = SPEEDS[S.speed]; document.getElementById("spdv").textContent = v + "x"; spd.setAttribute("aria-valuetext", v + " times"); });
  document.getElementById("slow").addEventListener("change", function (e) { S.slow = e.target.checked; });
  document.getElementById("stretch").addEventListener("change", function (e) { S.stretch = e.target.checked; draw(); });
  var sc = document.getElementById("scrub");
  sc.addEventListener("input", function () { S.interacted = true; hideHint(); setT(parseInt(sc.value, 10) / 1000 * T); });
  document.addEventListener("keydown", function (e) {
    var tg = e.target && e.target.tagName;
    if (tg === "INPUT" || tg === "BUTTON" || tg === "SELECT" || e.ctrlKey || e.metaKey || e.altKey) { return; }
    if (e.key === " ") { e.preventDefault(); play(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
    else if (e.key === "Home") { e.preventDefault(); S.playing = false; setT(0); draw(); }
    else if (e.key === "n" || e.key === "N") { jump(1); }
    else if (e.key === "p" || e.key === "P") { jump(-1); }
  });
  // chromatogram: click / drag to scrub
  var cc = document.getElementById("cv-chr"), down = false;
  function fromEvent(e) { var r = cc.getBoundingClientRect(), P = chrGeom(); S.interacted = true; hideHint(); setT((e.clientX - r.left - P.L) / P.pw * T); }
  cc.addEventListener("pointerdown", function (e) { down = true; try { cc.setPointerCapture(e.pointerId); } catch (x) { } fromEvent(e); });
  cc.addEventListener("pointermove", function (e) { if (down) { fromEvent(e); } });
  cc.addEventListener("pointerup", function () { down = false; });
  cc.addEventListener("pointercancel", function () { down = false; });
  // column: hover tooltip and click to select
  var cv = document.getElementById("cv-col"), tip = document.getElementById("tip");
  function nearest(e) {
    var r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, best = -1, bd = 1e9;
    for (var i = 0; i < nA; i++) {
      var a = A[i], X = centre(a, S.t); if (X < 0 || X > 1.0) { continue; }
      var cx = G.bx0 + X * G.bedW, d = Math.abs(mx - cx), tol = Math.max(10, 2.5 * Math.max(3, sigx(a, Math.min(X, 1)) * G.bedW));
      if (my > G.by0 - 40 && my < G.by1 + 4 && d < tol && d < bd) { bd = d; best = i; }
    }
    return { i: best, mx: mx, my: my };
  }
  cv.addEventListener("pointermove", function (e) {
    var h = nearest(e);
    if (h.i !== S.hover) { S.hover = h.i; if (!S.playing) { draw(); } }
    if (h.i >= 0) {
      var a = A[h.i], X = centre(a, S.t), p = pctAt(clamp(X, 0, 1), S.t);
      tip.textContent = a.name + ": " + f(X * D.col.L_mm, 0) + " mm from the inlet, k = " + fk(kAt(a, p)) + ", " + f(p, 0) + " %B at the band";
      tip.style.display = "block"; tip.style.left = clamp(h.mx + 12, 4, CV.col.w - tip.offsetWidth - 4) + "px"; tip.style.top = clamp(h.my + 14, 4, CV.col.h - 26) + "px"; cv.style.cursor = "pointer";
    } else { tip.style.display = "none"; cv.style.cursor = "default"; }
  });
  cv.addEventListener("pointerleave", function () { tip.style.display = "none"; if (S.hover !== -1) { S.hover = -1; if (!S.playing) { draw(); } } });
  cv.addEventListener("click", function (e) { var h = nearest(e); select(h.i >= 0 ? (S.sel === h.i ? -1 : h.i) : -1); });
  window.addEventListener("resize", function () { resizeAll(); });
  if (window.ResizeObserver) { var ro = new ResizeObserver(function () { resizeAll(); }); ro.observe(document.getElementById("colwrap")); ro.observe(document.getElementById("chromwrap")); }
}

/* ---------- start ---------- */
function init() {
  if (nA === 0) { document.getElementById("main").textContent = "No analytes to show."; return; }
  var k = 0; order.forEach(function (i) { k++; A[i].num = k; });
  var foot = document.getElementById("foot");
  foot.textContent = "Model: " + D.col.L_mm + " x " + D.col.id_mm + " mm column, " + D.col.dp_um + " um particles, " + D.col.pore_A + " A pores, " + D.col.ligand + ", flow " + D.flow + " mL/min, t0 = " + f(t0, 2) + " min, t_D = " + f(tD, 2) + " min. " +
    "Schematic: particles, bristles and the outlet tube are not to scale; band widths are the model's spatial sigma (drawn at least 3 px wide). Teaching-grade LSS model, not a prediction for a real column.";
  buildList(); bind(); layout(); draw();
}
if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", init); } else { init(); }
})();
"""

TEMPLATE = (
    "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
    "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
    "<title>RP-HPLC Studio: inside the column</title>\n<style>__CSS__</style></head>\n<body>\n__BODY__\n"
    "<script id=\"studio-data\" type=\"application/json\">__DATA__</script>\n<script>__JS__</script>\n</body></html>\n"
)


def render(data_json: str, height: int) -> str:
    """Assemble the page.  ``data_json`` must already be script-safe (see ``viz._json_for_script``)."""
    css = CSS.replace("__HEIGHT__", str(int(height)))
    return (TEMPLATE.replace("__CSS__", css).replace("__BODY__", BODY.strip())
            .replace("__JS__", JS).replace("__DATA__", data_json))
