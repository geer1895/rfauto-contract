/* rfauto · Contract v1.1.0 — Precision RF Engineering Tools & Renderers
 * Zero external deps, zero CDN URLs, pure CSS-token SVG & complex algebra.
 *   - computeImpedanceReadout: exact Γ -> Z, Y, VSWR, RL, L_eq / C_eq
 *   - renderStabilityGainSvg: dual-pane μ/μ'/K + MAG/MSG/Mason U/NFmin
 *   - renderLMatchSmithSvg: Smith chart with 2-arc L-section match trajectory
 *   - renderCornerEnvelopeSvg: multi-corner envelope cloud + red mask bands
 *   - exportSvgStandalone: CSS-variable-resolved standalone .svg download
 */

let _btClipSeq = 0;
function nextBtClip(prefix) {
  _btClipSeq += 1;
  return `${prefix}_${_btClipSeq}`;
}

function esc(v) {
  return String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function niceTicks(min, max, count = 5) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return [min || 0];
  const raw = (max - min) / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const mult = norm <= 1.5 ? 1 : norm <= 3.5 ? 2 : norm <= 7.5 ? 5 : 10;
  const step = mult * mag;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) {
    out.push(Number(v.toFixed(6)));
  }
  return out.length ? out : [min, max];
}

function fmtTick(v) {
  const av = Math.abs(v);
  if (av >= 100) return v.toFixed(0);
  if (av >= 10) return v.toFixed(1);
  if (av >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

/** Exact complex reflection Γ -> Z, Y, VSWR, RL, and series L_eq / C_eq. */
export function computeImpedanceReadout(re, im, freqGhz, z0 = 50) {
  if (!Number.isFinite(re) || !Number.isFinite(im)) return null;
  const mag = Math.hypot(re, im);
  const angDeg = (Math.atan2(im, re) * 180) / Math.PI;
  const vswr = mag >= 0.999 ? Infinity : (1 + mag) / Math.max(1e-6, 1 - mag);
  const rlDb = -20 * Math.log10(Math.max(mag, 1e-6));
  const den = (1 - re) * (1 - re) + im * im;
  if (den <= 1e-12) {
    return { mag, angDeg, vswr, rlDb, zRe: Infinity, zIm: 0, yReMs: 0, yImMs: 0, eqLabel: "Open" };
  }
  const rNorm = (1 - re * re - im * im) / den;
  const xNorm = (2 * im) / den;
  const zRe = z0 * rNorm;
  const zIm = z0 * xNorm;
  const zSq = zRe * zRe + zIm * zIm;
  const yReMs = zSq > 1e-12 ? (zRe / zSq) * 1000 : 0;
  const yImMs = zSq > 1e-12 ? (-zIm / zSq) * 1000 : 0;
  let eqLabel = "Resistive";
  if (freqGhz > 0 && Math.abs(zIm) > 0.05) {
    const w = 2 * Math.PI * freqGhz * 1e9;
    if (zIm > 0) eqLabel = `L = ${((zIm / w) * 1e9).toFixed(2)} nH`;
    else eqLabel = `C = ${((-1 / (w * zIm)) * 1e12).toFixed(2)} pF`;
  }
  return { mag, angDeg, vswr, rlDb, zRe, zIm, yReMs, yImMs, eqLabel };
}

/** Dual-pane 2-port stability (μ, μ', K) & gain ceiling (MSG, MAG, Mason U, NFmin) SVG. */
export function renderStabilityGainSvg(freqGhz, twoPort, noise, opts = {}) {
  const width = opts.width || 880;
  const height = opts.height || 370;
  if (!freqGhz || !freqGhz.length || !twoPort) {
    return `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">
      <rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>
      <text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="var(--t3)" font-size="13">—</text>
    </svg>`;
  }
  const pl = 62;
  const pr = 24;
  const pt = 28;
  const pb = 42;
  const gap = 28;
  const pw = width - pl - pr;
  const totalPh = height - pt - pb - gap;
  const h1 = Math.round(totalPh * 0.46);
  const h2 = totalPh - h1;
  const p1Top = pt;
  const p2Top = pt + h1 + gap;

  const f0 = freqGhz[0];
  const f1 = freqGhz[freqGhz.length - 1];
  const fSpan = Math.max(f1 - f0, 1e-9);
  const tx = (f) => pl + ((f - f0) / fSpan) * pw;

  // Stability factors clamped softly to [0, 4] so μ=1 boundary stays vivid
  const stabSeries = [
    { name: "μ", color: "var(--pass)", y: twoPort.mu || [], dash: null },
    { name: "μ'", color: "var(--s21)", y: twoPort.mu_prime || [], dash: null },
    { name: "K", color: "var(--copper)", y: twoPort.k || [], dash: "5 3" },
  ];
  let sMax = 2.0;
  stabSeries.forEach((s) =>
    s.y.forEach((v) => {
      if (v != null && Number.isFinite(v) && v > sMax) sMax = Math.min(v * 1.1, 4.5);
    })
  );
  const sMin = 0.0;
  const ty1 = (v) => p1Top + ((sMax - Math.max(sMin, Math.min(sMax, v))) / (sMax - sMin)) * h1;

  // Gain ceilings pane
  const gainSeries = [
    { name: "MSG", color: "var(--s11)", y: twoPort.msg_db || [], dash: "4 3" },
    { name: "MAG", color: "var(--pass)", y: twoPort.mag_db || [], dash: null },
    { name: "Mason U", color: "var(--copper)", y: twoPort.mason_u_db || [], dash: null },
  ];
  if (noise && Array.isArray(noise.fmin_db) && noise.fmin_db.length) {
    const nx =
      Array.isArray(noise.freq_ghz) && noise.freq_ghz.length === noise.fmin_db.length
        ? noise.freq_ghz
        : freqGhz;
    if (nx.length === noise.fmin_db.length) {
      gainSeries.push({
        name: "NFmin",
        color: "var(--noise)",
        x: nx,
        y: noise.fmin_db,
        dash: "2 2",
      });
    }
  }
  let gMin = Infinity;
  let gMax = -Infinity;
  gainSeries.forEach((s) =>
    s.y.forEach((v) => {
      if (v != null && Number.isFinite(v) && Math.abs(v) < 80) {
        if (v < gMin) gMin = v;
        if (v > gMax) gMax = v;
      }
    })
  );
  if (!Number.isFinite(gMin)) {
    gMin = 0;
    gMax = 30;
  }
  const gPad = Math.max(2, (gMax - gMin) * 0.12);
  gMin -= gPad;
  gMax += gPad;
  const ty2 = (v) => p2Top + ((gMax - v) / Math.max(gMax - gMin, 1e-6)) * h2;

  const c1 = nextBtClip("sg1");
  const c2 = nextBtClip("sg2");
  const parts = [
    `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">`,
    `<defs><clipPath id="${c1}"><rect x="${pl}" y="${p1Top}" width="${pw}" height="${h1}"/></clipPath>` +
      `<clipPath id="${c2}"><rect x="${pl}" y="${p2Top}" width="${pw}" height="${h2}"/></clipPath></defs>`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>`,
  ];

  // X grid + ticks
  for (const fv of niceTicks(f0, f1, 6)) {
    const xx = tx(fv);
    parts.push(
      `<line x1="${xx.toFixed(1)}" y1="${p1Top}" x2="${xx.toFixed(1)}" y2="${p2Top + h2}" stroke="var(--grid)" stroke-width="1"/>`,
      `<text x="${xx.toFixed(1)}" y="${p2Top + h2 + 16}" text-anchor="middle" fill="var(--t3)" font-size="11" font-family="var(--font-mono)">${esc(fmtTick(fv))}</text>`
    );
  }
  parts.push(
    `<text x="${pl + pw}" y="${height - 6}" text-anchor="end" fill="var(--t2)" font-size="10" font-family="var(--font-mono)">GHz</text>`
  );

  // Pane 1: Stability
  for (const yv of niceTicks(sMin, sMax, 4)) {
    const yy = ty1(yv);
    parts.push(
      `<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${pl + pw}" y2="${yy.toFixed(1)}" stroke="var(--grid-major)" stroke-width="1"/>`,
      `<text x="${pl - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">${esc(fmtTick(yv))}</text>`
    );
  }
  parts.push(
    `<text x="${pl}" y="${p1Top - 8}" fill="var(--t2)" font-size="10.5" font-weight="600">μ / μ' / K (μ &gt; 1 = Unconditional)</text>`,
    `<g clip-path="url(#${c1})">`
  );
  // Shaded unsafe zone μ < 1.0
  const yOne = ty1(1.0);
  parts.push(
    `<rect x="${pl}" y="${yOne.toFixed(1)}" width="${pw}" height="${Math.max(1, p1Top + h1 - yOne).toFixed(1)}" fill="var(--fail)" fill-opacity="0.09"/>`,
    `<line x1="${pl}" y1="${yOne.toFixed(1)}" x2="${pl + pw}" y2="${yOne.toFixed(1)}" stroke="var(--fail)" stroke-width="1.2" stroke-dasharray="4 3"/>`
  );
  stabSeries.forEach((s) => {
    const segs = [];
    for (let i = 0; i < freqGhz.length; i++) {
      const v = s.y[i];
      if (v == null || !Number.isFinite(v)) continue;
      segs.push(`${tx(freqGhz[i]).toFixed(1)},${ty1(v).toFixed(1)}`);
    }
    if (segs.length) {
      const dash = s.dash ? ` stroke-dasharray="${s.dash}"` : "";
      parts.push(`<polyline fill="none" stroke="${s.color}" stroke-width="2"${dash} points="${segs.join(" ")}"/>`);
    }
  });
  parts.push(
    `</g><line x1="${pl}" y1="${p1Top + h1}" x2="${pl + pw}" y2="${p1Top + h1}" stroke="var(--border-strong)" stroke-width="1"/>`
  );
  // Pane 1 inline legend
  let lx = pl + pw;
  for (let i = stabSeries.length - 1; i >= 0; i--) {
    const s = stabSeries[i];
    parts.push(`<text x="${lx}" y="${p1Top - 8}" text-anchor="end" fill="${s.color}" font-size="10.5" font-family="var(--font-mono)" font-weight="600">${esc(s.name)}</text>`);
    lx -= s.name.length * 8 + 18;
  }

  // Pane 2: Gain Ceilings
  for (const yv of niceTicks(gMin, gMax, 5)) {
    const yy = ty2(yv);
    parts.push(
      `<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${pl + pw}" y2="${yy.toFixed(1)}" stroke="var(--grid-major)" stroke-width="1"/>`,
      `<text x="${pl - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">${esc(fmtTick(yv))}</text>`
    );
  }
  parts.push(
    `<text x="${pl}" y="${p2Top - 8}" fill="var(--t2)" font-size="10.5" font-weight="600">Gain Ceilings / NFmin (dB)</text>`,
    `<g clip-path="url(#${c2})">`
  );
  gainSeries.forEach((s) => {
    const sx = Array.isArray(s.x) && s.x.length === s.y.length ? s.x : freqGhz;
    let seg = [];
    const flush = () => {
      if (seg.length > 1) {
        const dash = s.dash ? ` stroke-dasharray="${s.dash}"` : "";
        parts.push(`<polyline fill="none" stroke="${s.color}" stroke-width="2"${dash} points="${seg.join(" ")}"/>`);
      }
      seg = [];
    };
    for (let i = 0; i < sx.length; i++) {
      const v = s.y[i];
      if (v == null || !Number.isFinite(v) || Math.abs(v) >= 80) {
        flush();
        continue;
      }
      seg.push(`${tx(sx[i]).toFixed(1)},${ty2(v).toFixed(1)}`);
    }
    flush();
  });
  parts.push(
    `</g><line x1="${pl}" y1="${p2Top + h2}" x2="${pl + pw}" y2="${p2Top + h2}" stroke="var(--border-strong)" stroke-width="1"/>`
  );
  let gx = pl + pw;
  for (let i = gainSeries.length - 1; i >= 0; i--) {
    const s = gainSeries[i];
    parts.push(`<text x="${gx}" y="${p2Top - 8}" text-anchor="end" fill="${s.color}" font-size="10.5" font-family="var(--font-mono)" font-weight="600">${esc(s.name)}</text>`);
    gx -= s.name.length * 7.5 + 18;
  }

  parts.push(`</svg>`);
  return parts.join("");
}

/** Smith Chart SVG highlighting exact L-section 2-arc impedance matching trajectory to 50 Ω. */
export function renderLMatchSmithSvg(re, im, gammaLoad, sol, size = 300) {
  const cx = size / 2;
  const cy = size / 2 - 8;
  const R = size * 0.41;
  const px = (u) => cx + u * R;
  const py = (v) => cy - v * R;
  const clipId = nextBtClip("lmSmith");

  const parts = [
    `<svg class="rf-plot-svg" viewBox="0 0 ${size} ${size}">`,
    `<defs><clipPath id="${clipId}"><circle cx="${cx}" cy="${cy}" r="${R}"/></clipPath></defs>`,
    `<rect x="0" y="0" width="${size}" height="${size}" fill="var(--plot)"/>`,
    `<circle cx="${cx}" cy="${cy}" r="${R}" fill="var(--plot)" stroke="var(--border-strong)" stroke-width="1.2"/>`,
    `<g clip-path="url(#${clipId})">`,
    `<line x1="${cx - R}" y1="${cy}" x2="${cx + R}" y2="${cy}" stroke="var(--grid-major)" stroke-width="1"/>`,
  ];
  for (const rVal of [0.2, 0.5, 1, 2, 5]) {
    parts.push(
      `<circle cx="${px(rVal / (1 + rVal)).toFixed(1)}" cy="${cy}" r="${((1 / (1 + rVal)) * R).toFixed(1)}" fill="none" stroke="${rVal === 1 ? "var(--border-strong)" : "var(--grid-major)"}" stroke-width="${rVal === 1 ? "1.1" : "0.8"}"/>`
    );
  }
  for (const xVal of [0.5, 1, 2]) {
    const xr = (1 / xVal) * R;
    parts.push(
      `<circle cx="${px(1).toFixed(1)}" cy="${py(1 / xVal).toFixed(1)}" r="${xr.toFixed(1)}" fill="none" stroke="var(--grid)" stroke-width="0.8"/>`,
      `<circle cx="${px(1).toFixed(1)}" cy="${py(-1 / xVal).toFixed(1)}" r="${xr.toFixed(1)}" fill="none" stroke="var(--grid)" stroke-width="0.8"/>`
    );
  }
  // Rotated g=1 unit conductance circle (essential visual aid for L-match!)
  parts.push(
    `<circle cx="${px(-0.5).toFixed(1)}" cy="${cy}" r="${(0.5 * R).toFixed(1)}" fill="none" stroke="var(--int)" stroke-opacity="0.35" stroke-width="1" stroke-dasharray="3 3"/>`
  );
  // Muted full sweep trace
  if (re && re.length) {
    const sp = re.map((u, i) => `${px(u).toFixed(1)},${py(im[i]).toFixed(1)}`).join(" ");
    parts.push(`<polyline fill="none" stroke="var(--t3)" stroke-opacity="0.45" stroke-width="1.4" points="${sp}"/>`);
  }
  // Active L-match trajectory arcs
  if (sol && Array.isArray(sol.arc1) && sol.arc1.length) {
    const p1 = sol.arc1.map((pt) => `${px(pt.re).toFixed(1)},${py(pt.im).toFixed(1)}`).join(" ");
    parts.push(`<polyline fill="none" stroke="var(--copper)" stroke-width="2.6" stroke-linecap="round" points="${p1}"/>`);
    const mid = sol.arc1[sol.arc1.length - 1];
    parts.push(`<circle cx="${px(mid.re).toFixed(1)}" cy="${py(mid.im).toFixed(1)}" r="3.8" fill="var(--copper)" stroke="var(--plot)" stroke-width="1.2"/>`);
  }
  if (sol && Array.isArray(sol.arc2) && sol.arc2.length) {
    const p2 = sol.arc2.map((pt) => `${px(pt.re).toFixed(1)},${py(pt.im).toFixed(1)}`).join(" ");
    parts.push(`<polyline fill="none" stroke="var(--pass)" stroke-width="2.6" stroke-linecap="round" points="${p2}"/>`);
  }
  // Load start dot & 50 Ohm bullseye
  if (gammaLoad) {
    parts.push(
      `<circle cx="${px(gammaLoad.re).toFixed(1)}" cy="${py(gammaLoad.im).toFixed(1)}" r="5" fill="var(--s11)" stroke="var(--plot)" stroke-width="1.4"/>`
    );
  }
  parts.push(
    `<circle cx="${cx}" cy="${cy}" r="4.5" fill="var(--pass)" stroke="var(--plot)" stroke-width="1.5"/>`,
    `</g>`,
    `<text x="${cx}" y="${size - 9}" text-anchor="middle" fill="var(--t3)" font-size="10" font-family="var(--font-mono)">Z_L → Arc1 → Arc2 → 50 Ω</text>`,
    `</svg>`
  );
  return parts.join("");
}

/** Multi-corner envelope cloud SVG overlaying passing/failing corners + red spec mask boxes. */
export function renderCornerEnvelopeSvg(batchData, pair = "S21", width = 880, height = 280) {
  const envs = (batchData && batchData.envelopes) || [];
  const field = pair === "S11" ? "s11_db" : "s21_db";
  const active = envs.filter((e) => Array.isArray(e[field]) && e[field].length && e.freq_ghz.length);
  if (!active.length) {
    return `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">
      <rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>
      <text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="var(--t3)" font-size="13">—</text>
    </svg>`;
  }
  const pl = 62;
  const pr = 22;
  const pt = 28;
  const pb = 42;
  const pw = width - pl - pr;
  const ph = height - pt - pb;

  let fMin = Infinity;
  let fMax = -Infinity;
  let yMin = Infinity;
  let yMax = -Infinity;
  active.forEach((e) => {
    e.freq_ghz.forEach((f) => {
      if (f < fMin) fMin = f;
      if (f > fMax) fMax = f;
    });
    e[field].forEach((y) => {
      if (Number.isFinite(y)) {
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
    });
  });
  const pad = Math.max(1.5, (yMax - yMin) * 0.12);
  yMin -= pad;
  yMax += pad;
  const tx = (f) => pl + ((f - fMin) / Math.max(fMax - fMin, 1e-9)) * pw;
  const ty = (y) => pt + ((yMax - y) / Math.max(yMax - yMin, 1e-9)) * ph;
  const clipId = nextBtClip("envClip");

  const parts = [
    `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">`,
    `<defs><clipPath id="${clipId}"><rect x="${pl}" y="${pt}" width="${pw}" height="${ph}"/></clipPath></defs>`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>`,
  ];
  for (const yv of niceTicks(yMin, yMax, 5)) {
    const yy = ty(yv);
    parts.push(
      `<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${pl + pw}" y2="${yy.toFixed(1)}" stroke="var(--grid-major)" stroke-width="1"/>`,
      `<text x="${pl - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">${esc(fmtTick(yv))}</text>`
    );
  }
  for (const fv of niceTicks(fMin, fMax, 6)) {
    const xx = tx(fv);
    parts.push(
      `<line x1="${xx.toFixed(1)}" y1="${pt}" x2="${xx.toFixed(1)}" y2="${pt + ph}" stroke="var(--grid)" stroke-width="1"/>`,
      `<text x="${xx.toFixed(1)}" y="${pt + ph + 15}" text-anchor="middle" fill="var(--t3)" font-size="11" font-family="var(--font-mono)">${esc(fmtTick(fv))}</text>`
    );
  }
  parts.push(
    `<text x="${pl - 8}" y="${pt - 8}" text-anchor="end" fill="var(--t2)" font-size="10" font-family="var(--font-mono)">dB</text>`,
    `<text x="${pl}" y="${pt - 8}" fill="var(--t2)" font-size="10.5" font-weight="600">${esc(pair)} · ${active.length} Corners</text>`,
    `<text x="${pl + pw}" y="${height - 6}" text-anchor="end" fill="var(--t2)" font-size="10" font-family="var(--font-mono)">GHz</text>`,
    `<g clip-path="url(#${clipId})">`
  );

  // Masks matching selected pair
  const masks = ((batchData && batchData.masks) || []).filter((m) => !m.pair || m.pair === pair);
  masks.forEach((m) => {
    const mx1 = tx(Math.max(fMin, m.f_lo));
    const mx2 = tx(Math.min(fMax, m.f_hi));
    if (mx2 <= mx1) return;
    const isUpper = m.op === "<=" || m.op === "<";
    const my1 = isUpper ? pt : ty(m.limit_db);
    const my2 = isUpper ? ty(m.limit_db) : pt + ph;
    const lineY = isUpper ? my2 : my1;
    parts.push(
      `<rect x="${mx1.toFixed(1)}" y="${my1.toFixed(1)}" width="${(mx2 - mx1).toFixed(1)}" height="${Math.max(2, my2 - my1).toFixed(1)}" fill="var(--fail)" fill-opacity="0.14"/>`,
      `<line x1="${mx1.toFixed(1)}" y1="${lineY.toFixed(1)}" x2="${mx2.toFixed(1)}" y2="${lineY.toFixed(1)}" stroke="var(--fail)" stroke-width="1.6"/>`
    );
  });

  // Pass corners first, failing corners bold on top
  active.forEach((e, i) => {
    const pts = e.freq_ghz.map((f, j) => `${tx(f).toFixed(1)},${ty(e[field][j]).toFixed(1)}`).join(" ");
    if (e.passed) {
      parts.push(
        `<polyline fill="none" stroke="${i === 0 ? "var(--copper)" : "var(--s21)"}" stroke-opacity="${i === 0 ? "0.95" : "0.62"}" stroke-width="${i === 0 ? "2.1" : "1.5"}" points="${pts}"/>`
      );
    }
  });
  active.forEach((e) => {
    if (!e.passed) {
      const pts = e.freq_ghz.map((f, j) => `${tx(f).toFixed(1)},${ty(e[field][j]).toFixed(1)}`).join(" ");
      parts.push(
        `<polyline fill="none" stroke="var(--fail)" stroke-width="2" stroke-dasharray="5 3" points="${pts}"/>`
      );
    }
  });
  parts.push(
    `</g><line x1="${pl}" y1="${pt + ph}" x2="${pl + pw}" y2="${pt + ph}" stroke="var(--border-strong)" stroke-width="1"/></svg>`
  );
  return parts.join("");
}

/** Interactive N×N S-Matrix thumbnail grid HTML (1P..4P) with clickable cells. */
export function renderSMatrixGridHtml(matrixGrid, activePair = "S11") {
  if (!matrixGrid || !Array.isArray(matrixGrid.cells) || !matrixGrid.n_ports) {
    return `<div class="rf-empty--inline"><span>—</span></div>`;
  }
  const n = matrixGrid.n_ports;
  const cells = matrixGrid.cells;
  const cols = `repeat(${n}, minmax(0, 1fr))`;
  let html = `<div class="nx-smat-grid" style="grid-template-columns:${cols}">`;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const pair = `S${i + 1}${j + 1}`;
      const arr = cells[i]?.[j] || [];
      const valid = arr.filter((v) => v != null && Number.isFinite(v));
      let lo = valid.length ? Math.min(...valid) : -40;
      let hi = valid.length ? Math.max(...valid) : 0;
      if (hi - lo < 2) {
        lo -= 2;
        hi += 2;
      }
      const w = 180;
      const h = 74;
      const pad = 8;
      const pts = arr
        .map((v, k) => {
          if (v == null || !Number.isFinite(v)) return "";
          const x = pad + (k / Math.max(1, arr.length - 1)) * (w - pad * 2);
          const y = pad + ((hi - v) / Math.max(hi - lo, 1e-6)) * (h - pad * 2);
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .filter(Boolean)
        .join(" ");
      const col = i === j ? "var(--s11)" : i > j ? "var(--s21)" : "var(--s12)";
      const minV = valid.length ? Math.min(...valid).toFixed(1) : "—";
      const maxV = valid.length ? Math.max(...valid).toFixed(1) : "—";
      const isAct = pair === activePair ? " is-active" : "";
      html +=
        `<button type="button" class="nx-smat-cell${isAct}" data-smat-pair="${pair}">` +
        `<div class="nx-smat-cell__head"><b>${pair}</b><span>${minV}..${maxV} dB</span></div>` +
        `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">` +
        `<rect x="0" y="0" width="${w}" height="${h}" fill="var(--plot)"/>` +
        `<line x1="0" y1="${h / 2}" x2="${w}" y2="${h / 2}" stroke="var(--grid-major)" stroke-width="0.8"/>` +
        (pts ? `<polyline fill="none" stroke="${col}" stroke-width="1.8" points="${pts}"/>` : "") +
        `</svg></button>`;
    }
  }
  html += `</div>`;
  return html;
}

/** Interactive RF Cascade Chain stage-by-stage Gain / NF / IIP3 waterfall SVG. */
export function renderCascadeWaterfallSvg(cascadeData, width = 760, height = 228) {
  const rows = (cascadeData && cascadeData.stages) || [];
  if (!rows.length) {
    return `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">
      <rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>
      <text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="var(--t3)" font-size="12">—</text>
    </svg>`;
  }
  const pl = 56;
  const pr = 56;
  const pt = 34;
  const pb = 42;
  const pw = width - pl - pr;
  const ph = height - pt - pb;
  const n = rows.length;
  const tx = (i) => (n === 1 ? pl + pw / 2 : pl + (i / (n - 1)) * pw);

  const gVals = rows.map((r) => r.cum_gain_db);
  const nfVals = rows.map((r) => r.cum_nf_db);
  const allLeft = gVals.concat(nfVals);
  let yMin = Math.min(0, ...allLeft) - 2;
  let yMax = Math.max(10, ...allLeft) + 4;
  const tyL = (v) => pt + ((yMax - v) / Math.max(yMax - yMin, 1)) * ph;

  const ipVals = rows.map((r) => r.cum_iip3_dbm);
  let iMin = Math.min(...ipVals) - 4;
  let iMax = Math.max(...ipVals) + 4;
  if (iMax - iMin < 4) {
    iMin -= 2;
    iMax += 2;
  }
  const tyR = (v) => pt + ((iMax - v) / Math.max(iMax - iMin, 1)) * ph;

  const parts = [
    `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>`,
  ];
  for (const yv of niceTicks(yMin, yMax, 5)) {
    const yy = tyL(yv);
    parts.push(
      `<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${pl + pw}" y2="${yy.toFixed(1)}" stroke="var(--grid)" stroke-width="1"/>`,
      `<text x="${pl - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--t3)" font-size="10" font-family="var(--font-mono)">${esc(fmtTick(yv))}</text>`
    );
  }
  for (const iv of niceTicks(iMin, iMax, 4)) {
    const yy = tyR(iv);
    const lbl = Math.abs(iv) < 1e-9 ? "0" : fmtTick(iv);
    parts.push(
      `<text x="${pl + pw + 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="start" fill="var(--copper)" font-size="10" font-family="var(--font-mono)">${esc(lbl)}</text>`
    );
  }
  const gPts = rows.map((r, i) => `${tx(i).toFixed(1)},${tyL(r.cum_gain_db).toFixed(1)}`).join(" ");
  const nfPts = rows.map((r, i) => `${tx(i).toFixed(1)},${tyL(r.cum_nf_db).toFixed(1)}`).join(" ");
  const ipPts = rows.map((r, i) => `${tx(i).toFixed(1)},${tyR(r.cum_iip3_dbm).toFixed(1)}`).join(" ");
  parts.push(
    `<polyline fill="none" stroke="var(--s21)" stroke-width="2.2" points="${gPts}"/>`,
    `<polyline fill="none" stroke="var(--pass)" stroke-width="2.2" stroke-dasharray="5 3" points="${nfPts}"/>`,
    `<polyline fill="none" stroke="var(--copper)" stroke-width="2.2" points="${ipPts}"/>`
  );
  rows.forEach((r, i) => {
    const xx = tx(i);
    parts.push(
      `<line x1="${xx.toFixed(1)}" y1="${pt}" x2="${xx.toFixed(1)}" y2="${pt + ph}" stroke="var(--grid-major)" stroke-width="0.8" stroke-dasharray="2 3"/>`,
      `<circle cx="${xx.toFixed(1)}" cy="${tyL(r.cum_gain_db).toFixed(1)}" r="3.8" fill="var(--s21)"/>`,
      `<circle cx="${xx.toFixed(1)}" cy="${tyL(r.cum_nf_db).toFixed(1)}" r="3.8" fill="var(--pass)"/>`,
      `<circle cx="${xx.toFixed(1)}" cy="${tyR(r.cum_iip3_dbm).toFixed(1)}" r="3.8" fill="var(--copper)"/>`,
      `<text x="${xx.toFixed(1)}" y="${pt + ph + 16}" text-anchor="middle" fill="var(--t2)" font-size="10.5" font-weight="600">${esc(r.name)}</text>`,
      `<text x="${xx.toFixed(1)}" y="${pt + ph + 29}" text-anchor="middle" fill="var(--t3)" font-size="9.5" font-family="var(--font-mono)">G:${r.cum_gain_db} / NF:${r.cum_nf_db}</text>`
    );
  });
  parts.push(
    `<text x="${pl}" y="17" fill="var(--s21)" font-size="10.5" font-weight="600">Cum Gain (dB)</text>`,
    `<text x="${pl + 102}" y="17" fill="var(--pass)" font-size="10.5" font-weight="600">Cum NF (dB)</text>`,
    `<text x="${pl + pw}" y="17" text-anchor="end" fill="var(--copper)" font-size="10.5" font-weight="600">Cum IIP3 (dBm) →</text>`,
    `<line x1="${pl}" y1="${pt + ph}" x2="${pl + pw}" y2="${pt + ph}" stroke="var(--border-strong)" stroke-width="1"/>`,
    `</svg>`
  );
  return parts.join("");
}

/** Export any inline SVG element as a standalone .svg file with resolved CSS variables. */
export function exportSvgStandalone(svgEl, filename = "rfauto_plot.svg") {
  if (!svgEl) return false;
  const clone = svgEl.cloneNode(true);
  const rootStyle = getComputedStyle(document.documentElement);
  const resolveVars = (str) =>
    String(str).replace(/var\((--[\w-]+)\)/g, (_, nm) => {
      const val = rootStyle.getPropertyValue(nm).trim();
      return val || "#888888";
    });
  const walk = (node) => {
    if (node.nodeType === 1) {
      ["fill", "stroke", "color", "style"].forEach((attr) => {
        const raw = node.getAttribute(attr);
        if (raw && raw.includes("var(")) node.setAttribute(attr, resolveVars(raw));
      });
      if (node.getAttribute("font-family")?.includes("var(")) {
        node.setAttribute("font-family", "monospace");
      }
      Array.from(node.children).forEach(walk);
    }
  };
  walk(clone);
  const xml = '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone);
  const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
  return true;
}
