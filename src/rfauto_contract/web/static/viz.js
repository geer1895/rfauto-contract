/* rfauto · Contract v0.9.0 — Resolution-independent SVG RF chart engine (zero deps)
 * Matches rfauto V1 rf-splot aesthetics:
 *   - Full-bleed --plot instrument canvas
 *   - Optional split-scale dual panes (Reflection top / Transmission bottom)
 *   - Subtle --grid minor & --grid-major lines, crisp tabular monospace ticks
 *   - Inverted-triangle M1/M2 markers & dashed frequency guides
 *   - Unique incrementing clipPath IDs so hidden views never collide
 */

let _clipSeq = 0;

function nextClipId(prefix) {
  _clipSeq += 1;
  return `${prefix}_${_clipSeq}`;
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
  const rawStep = (max - min) / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const mult = norm <= 1.5 ? 1 : norm <= 3.5 ? 2 : norm <= 7.5 ? 5 : 10;
  const step = mult * mag;
  const start = Math.ceil(min / step) * step;
  const out = [];
  for (let v = start; v <= max + step * 1e-6; v += step) out.push(Number(v.toFixed(6)));
  return out.length ? out : [min, max];
}

function fmtTick(v) {
  const av = Math.abs(v);
  if (av >= 100) return v.toFixed(0);
  if (av >= 10) return v.toFixed(1);
  if (av >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

export function traceColorVar(name) {
  if (name === "S11" || name === "SDD11") return "var(--s11)";
  if (name === "S22" || name === "SDD22") return "var(--s22)";
  if (name === "S21" || name === "SDD21") return "var(--s21)";
  if (name === "S12") return "var(--s12)";
  if (name === "S31" || name === "SCD21") return "var(--s31)";
  if (name === "S33") return "var(--s33)";
  return "var(--copper)";
}

function isReflectionTrace(name) {
  const s = String(name || "").toUpperCase();
  return s === "S11" || s === "S22" || s === "S33" || s === "S44" || s === "SDD11" || s === "SDD22";
}

function _paneRange(paneTraces, lo, hi, corridorDb) {
  let yMin = Infinity;
  let yMax = -Infinity;
  for (const tr of paneTraces) {
    for (let i = lo; i <= hi; i++) {
      const y = tr.y[i];
      if (Number.isFinite(y)) {
        if (y < yMin) yMin = y;
        if (y > yMax) yMax = y;
      }
    }
  }
  if (corridorDb != null && Number.isFinite(corridorDb)) {
    yMin = Math.min(yMin, -corridorDb * 1.4);
    yMax = Math.max(yMax, corridorDb * 1.4);
  }
  if (!Number.isFinite(yMin)) return { yMin: -40, yMax: 5 };
  if (yMax - yMin < 1e-3) {
    yMin -= 1;
    yMax += 1;
  }
  const pad = (yMax - yMin) * 0.1;
  return { yMin: yMin - pad, yMax: yMax + pad };
}

/**
 * Compact live RF sparkline (retained as helper if needed anywhere).
 */
export function renderSparklineSvg(s11 = [], s21 = null) {
  const w = 260;
  const h = 76;
  const pad = 6;
  const all = s21 && s21.length ? s11.concat(s21) : s11;
  if (!all.length) return `<svg viewBox="0 0 ${w} ${h}"></svg>`;
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  if (hi - lo < 2) {
    lo -= 2;
    hi += 2;
  }
  const tx = (i, n) => pad + (i / Math.max(1, n - 1)) * (w - pad * 2);
  const ty = (y) => pad + ((hi - y) / (hi - lo)) * (h - pad * 2);
  const p1 = s11.map((y, i) => `${tx(i, s11.length).toFixed(1)},${ty(y).toFixed(1)}`).join(" ");
  const p2 =
    s21 && s21.length
      ? s21.map((y, i) => `${tx(i, s21.length).toFixed(1)},${ty(y).toFixed(1)}`).join(" ")
      : "";
  const midY = (h / 2).toFixed(1);
  return (
    `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">` +
    `<rect x="0" y="0" width="${w}" height="${h}" fill="var(--plot)"/>` +
    `<line x1="0" y1="${midY}" x2="${w}" y2="${midY}" stroke="var(--grid-major)" stroke-width="1"/>` +
    (p2
      ? `<polyline fill="none" stroke="var(--s21)" stroke-width="1.8" points="${p2}"/>`
      : "") +
    `<polyline fill="none" stroke="var(--s11)" stroke-width="1.8" points="${p1}"/>` +
    `</svg>`
  );
}

/**
 * Multi-trace S-parameter / phase / group delay / VSWR / mixed-mode / residual SVG.
 * Supports true `rfauto` V1 split-scale panes when `splitPanes: true` and yLabel === "dB".
 */
export function renderSplotSvg(opts) {
  const {
    freqGhz = [],
    traces = [],
    memory = null,
    masks = [],
    yLabel = "dB",
    corridorDb = null,
    zoomRange = null,
    cursorIdx = null,
    markers = [],
    splitPanes = false,
    width = 740,
    height = 330,
  } = opts;
  if (!freqGhz.length || !traces.length) {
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
  const totalPh = height - pt - pb;

  const lo = zoomRange ? Math.max(0, zoomRange[0]) : 0;
  const hi = zoomRange ? Math.min(freqGhz.length - 1, zoomRange[1]) : freqGhz.length - 1;
  const f0 = freqGhz[lo];
  const f1 = freqGhz[hi];
  const fSpan = Math.max(f1 - f0, 1e-9);
  const tx = (f) => pl + ((f - f0) / fSpan) * pw;

  // Decide whether to use dual split panes (Reflection top / Transmission bottom)
  const reflTraces = traces.filter((t) => isReflectionTrace(t.name));
  const transTraces = traces.filter((t) => !isReflectionTrace(t.name));
  const useSplit = Boolean(splitPanes && yLabel === "dB" && reflTraces.length && transTraces.length);
  const paneGap = useSplit ? 20 : 0;

  const panes = useSplit
    ? [
        {
          traces: reflTraces,
          top: pt,
          h: Math.round((totalPh - paneGap) * 0.54),
          label: "dB",
          tag: "REFL",
          rng: _paneRange(reflTraces, lo, hi, null),
        },
        {
          traces: transTraces,
          top: pt + Math.round((totalPh - paneGap) * 0.54) + paneGap,
          h: totalPh - paneGap - Math.round((totalPh - paneGap) * 0.54),
          label: "dB",
          tag: "TRANS",
          rng: _paneRange(transTraces, lo, hi, null),
        },
      ]
    : [
        {
          traces,
          top: pt,
          h: totalPh,
          label: yLabel,
          tag: "",
          rng: _paneRange(traces, lo, hi, corridorDb),
        },
      ];

  const clipId = nextClipId("sclip");
  const parts = [
    `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}" data-pl="${pl}" data-pr="${pr}" data-pt="${pt}" data-pb="${pb}" data-w="${width}" data-h="${height}" data-lo="${lo}" data-hi="${hi}">`,
    `<defs><clipPath id="${clipId}"><rect x="${pl}" y="${pt}" width="${pw}" height="${totalPh}"/></clipPath></defs>`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>`,
  ];

  // Vertical frequency grid & bottom ticks (shared across panes)
  const fTicks = niceTicks(f0, f1, 6);
  for (const fv of fTicks) {
    const xx = tx(fv);
    parts.push(
      `<line x1="${xx.toFixed(1)}" y1="${pt}" x2="${xx.toFixed(1)}" y2="${pt + totalPh}" stroke="var(--grid)" stroke-width="1"/>`,
      `<text x="${xx.toFixed(1)}" y="${pt + totalPh + 15}" text-anchor="middle" fill="var(--t3)" font-size="11" font-family="var(--font-mono)">${esc(fmtTick(fv))}</text>`
    );
  }
  parts.push(
    `<text x="${pl + pw}" y="${height - 6}" text-anchor="end" fill="var(--t2)" font-size="10" font-family="var(--font-mono)">GHz</text>`
  );

  // Render each pane with independent Y scale
  panes.forEach((p, pi) => {
    const { yMin, yMax } = p.rng;
    const ty = (y) => p.top + ((yMax - y) / Math.max(yMax - yMin, 1e-9)) * p.h;
    const pClip = nextClipId(`pane_${pi}`);

    parts.push(
      `<defs><clipPath id="${pClip}"><rect x="${pl}" y="${p.top}" width="${pw}" height="${p.h}"/></clipPath></defs>`
    );

    const yTicks = niceTicks(yMin, yMax, useSplit ? 4 : 6);
    yTicks.forEach((yv, ti) => {
      const yy = ty(yv);
      const isMajor = Math.abs(yv % 10) < 1e-6 || ti === 0;
      parts.push(
        `<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${pl + pw}" y2="${yy.toFixed(1)}" stroke="${isMajor ? "var(--grid-major)" : "var(--grid)"}" stroke-width="1"/>`,
        `<text x="${pl - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">${esc(fmtTick(yv))}</text>`
      );
    });

    // Subtle pane baseline & unit label cleanly placed above tick column
    parts.push(
      `<line x1="${pl}" y1="${(p.top + p.h).toFixed(1)}" x2="${pl + pw}" y2="${(p.top + p.h).toFixed(1)}" stroke="var(--border-strong)" stroke-width="1"/>`,
      `<text x="${pl - 8}" y="${p.top - 7}" text-anchor="end" fill="var(--t2)" font-size="10" font-family="var(--font-mono)">${esc(p.label)}</text>`
    );

    parts.push(`<g clip-path="url(#${pClip})">`);

    // Tolerance corridor (overlay / residual mode)
    if (!useSplit && corridorDb != null && corridorDb > 0) {
      const yHi = ty(corridorDb);
      const yLo = ty(-corridorDb);
      parts.push(
        `<rect x="${pl}" y="${yHi.toFixed(1)}" width="${pw}" height="${Math.max(1, yLo - yHi).toFixed(1)}" fill="var(--pass)" fill-opacity="0.10"/>`,
        `<line x1="${pl}" y1="${ty(0).toFixed(1)}" x2="${pl + pw}" y2="${ty(0).toFixed(1)}" stroke="var(--t3)" stroke-width="1" stroke-dasharray="3 3"/>`
      );
    }

    // Spec mask forbidden bands (matched per pane when m.pair is specified)
    if (yLabel === "dB" && masks && masks.length) {
      for (const m of masks) {
        const targetIsRefl = m.pair ? isReflectionTrace(m.pair) : null;
        if (useSplit && m.pair) {
          const paneIsRefl = p.tag === "REFL";
          if (targetIsRefl !== paneIsRefl) continue;
        } else if (pi !== 0) {
          continue;
        }
        const mx1 = tx(Math.max(f0, m.f_lo));
        const mx2 = tx(Math.min(f1, m.f_hi));
        if (mx2 <= mx1) continue;
        const isUpper = m.op === "<=" || m.op === "<";
        const my1 = isUpper ? p.top : ty(m.limit_db);
        const my2 = isUpper ? ty(m.limit_db) : p.top + p.h;
        const mh = Math.max(2, my2 - my1);
        const lineY = isUpper ? my2 : my1;
        parts.push(
          `<rect x="${mx1.toFixed(1)}" y="${my1.toFixed(1)}" width="${(mx2 - mx1).toFixed(1)}" height="${mh.toFixed(1)}" fill="var(--fail)" fill-opacity="0.12"/>`,
          `<line x1="${mx1.toFixed(1)}" y1="${lineY.toFixed(1)}" x2="${mx2.toFixed(1)}" y2="${lineY.toFixed(1)}" stroke="var(--fail)" stroke-width="1.6"/>`,
          `<text x="${((mx1 + mx2) / 2).toFixed(1)}" y="${(isUpper ? lineY - 6 : lineY + 13).toFixed(1)}" text-anchor="middle" fill="var(--fail)" font-size="10.5" font-family="var(--font-mono)" style="stroke:var(--plot);stroke-width:3;paint-order:stroke">${esc(m.op)} ${esc(m.limit_db)} dB</text>`
        );
      }
    }

    // Memory trace ghost overlay (VNA Store/Overlay)
    if (memory && Array.isArray(memory.freqGhz) && memory.traces && yLabel === "dB") {
      for (const tr of p.traces) {
        const mArr = memory.traces[tr.name];
        if (!Array.isArray(mArr) || !mArr.length) continue;
        const mPts = [];
        for (let i = 0; i < Math.min(memory.freqGhz.length, mArr.length); i++) {
          const mf = memory.freqGhz[i];
          const my = mArr[i];
          if (mf < f0 || mf > f1 || !Number.isFinite(my)) continue;
          mPts.push(`${tx(mf).toFixed(1)},${ty(my).toFixed(1)}`);
        }
        if (mPts.length > 1) {
          parts.push(
            `<polyline fill="none" stroke="${esc(tr.color)}" stroke-opacity="0.48" stroke-width="1.5" stroke-dasharray="5 3" points="${mPts.join(" ")}"/>`
          );
        }
      }
    }

    // Traces
    for (const tr of p.traces) {
      const pts = [];
      for (let i = lo; i <= hi; i++) {
        const y = tr.y[i];
        if (!Number.isFinite(y)) continue;
        pts.push(`${tx(freqGhz[i]).toFixed(1)},${ty(y).toFixed(1)}`);
      }
      if (pts.length) {
        const dash = tr.dash ? ` stroke-dasharray="${esc(tr.dash)}"` : "";
        parts.push(
          `<polyline fill="none" stroke="${esc(tr.color)}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"${dash} points="${pts.join(" ")}"/>`
        );
      }
    }

    // Trace-level inverted-triangle marker on pane 0 primary trace
    if (pi === 0) {
      markers.forEach((mk, mi) => {
        if (mk == null || mk < lo || mk > hi) return;
        const mx = tx(freqGhz[mk]);
        const col = mi === 0 ? "var(--copper)" : "var(--pass)";
        const t0 = p.traces[0];
        if (t0 && Number.isFinite(t0.y[mk])) {
          const my = ty(t0.y[mk]);
          parts.push(
            `<polygon points="${mx.toFixed(1)},${(my - 1).toFixed(1)} ${(mx - 4.5).toFixed(1)},${(my - 9).toFixed(1)} ${(mx + 4.5).toFixed(1)},${(my - 9).toFixed(1)}" fill="${col}"/>`
          );
        }
      });
    }

    // Cursor dots on every visible trace in this pane
    if (cursorIdx != null && cursorIdx >= lo && cursorIdx <= hi) {
      const cx = tx(freqGhz[cursorIdx]);
      for (const tr of p.traces) {
        const val = tr.y[cursorIdx];
        if (!Number.isFinite(val)) continue;
        parts.push(
          `<circle cx="${cx.toFixed(1)}" cy="${ty(val).toFixed(1)}" r="3.4" fill="${esc(tr.color)}" stroke="var(--plot)" stroke-width="1.3"/>`
        );
      }
    }

    parts.push(`</g>`);
  });

  // Full-height marker guide lines & M1/M2 labels (matching rfauto V1 rf-splot)
  parts.push(`<g clip-path="url(#${clipId})">`);
  markers.forEach((mk, mi) => {
    if (mk == null || mk < lo || mk > hi) return;
    const mx = tx(freqGhz[mk]);
    const col = mi === 0 ? "var(--copper)" : "var(--pass)";
    parts.push(
      `<line x1="${mx.toFixed(1)}" y1="${pt}" x2="${mx.toFixed(1)}" y2="${pt + totalPh}" stroke="${col}" stroke-width="1" stroke-dasharray="3 3"/>`
    );
  });
  if (cursorIdx != null && cursorIdx >= lo && cursorIdx <= hi) {
    const cx = tx(freqGhz[cursorIdx]);
    parts.push(
      `<line x1="${cx.toFixed(1)}" y1="${pt}" x2="${cx.toFixed(1)}" y2="${pt + totalPh}" stroke="var(--t2)" stroke-width="1" stroke-dasharray="2 2"/>`
    );
  }
  parts.push(`</g>`);

  // Marker top badges outside clip so never cropped
  markers.forEach((mk, mi) => {
    if (mk == null || mk < lo || mk > hi) return;
    const mx = tx(freqGhz[mk]);
    const col = mi === 0 ? "var(--copper)" : "var(--pass)";
    parts.push(
      `<text x="${mx.toFixed(1)}" y="${pt - 7}" text-anchor="middle" fill="${col}" font-size="10.5" font-weight="700" font-family="var(--font-mono)">M${mi + 1}</text>`
    );
  });

  parts.push(
    `<rect class="js-zoom-box" x="0" y="${pt}" width="0" height="${totalPh}" fill="var(--int)" fill-opacity="0.16" stroke="var(--int)" stroke-width="1" visibility="hidden"/>`,
    `</svg>`
  );
  return parts.join("");
}

/**
 * Full-grid Smith Chart SVG with resistance labels, ±X arcs, VSWR=2, Γopt, auto-zoom,
 * and optional live Stability Circles, Constant-NF Circles, and Constant-Q arcs.
 */
export function renderSmithSvg(opts) {
  const {
    re = [],
    im = [],
    gOptRe = null,
    gOptIm = null,
    cursorIdx = null,
    markers = [],
    probePoint = null,
    autoZoom = true,
    size = 300,
    overlays = null,
  } = opts;
  const cx = size / 2;
  const cy = size / 2 - 8;
  const R = size * 0.41;

  let maxMag = 0;
  for (let i = 0; i < re.length; i++) {
    const m = Math.hypot(re[i], im[i]);
    if (Number.isFinite(m) && m > maxMag) maxMag = m;
  }
  const zoomMax =
    autoZoom && maxMag > 0 && maxMag <= 0.35
      ? Math.max(0.15, Math.min(0.9, Math.ceil((maxMag * 1.25) / 0.05) * 0.05))
      : 1.0;
  const scale = R / zoomMax;
  const px = (u) => cx + u * scale;
  const py = (v) => cy - v * scale;
  const clipId = nextClipId("smithClip");

  const parts = [
    `<svg class="rf-plot-svg js-smith-svg" viewBox="0 0 ${size} ${size}" data-cx="${cx}" data-cy="${cy}" data-scale="${scale}" data-r="${R}" style="cursor:crosshair">`,
    `<defs><clipPath id="${clipId}"><circle cx="${cx}" cy="${cy}" r="${R}"/></clipPath></defs>`,
    `<rect x="0" y="0" width="${size}" height="${size}" fill="var(--plot)"/>`,
    `<circle cx="${cx}" cy="${cy}" r="${R}" fill="var(--plot)" stroke="var(--border-strong)" stroke-width="1.2"/>`,
    `<g clip-path="url(#${clipId})">`,
    `<line x1="${cx - R}" y1="${cy}" x2="${cx + R}" y2="${cy}" stroke="var(--grid-major)" stroke-width="1"/>`,
  ];
  for (const rVal of [0.2, 0.5, 1, 2, 5]) {
    const cr = (1 / (1 + rVal)) * scale;
    const ccx = px(rVal / (1 + rVal));
    parts.push(
      `<circle cx="${ccx.toFixed(1)}" cy="${cy}" r="${cr.toFixed(1)}" fill="none" stroke="var(--grid-major)" stroke-width="0.9"/>`
    );
  }
  for (const xVal of [0.2, 0.5, 1, 2, 5]) {
    const xr = (1 / xVal) * scale;
    parts.push(
      `<circle cx="${px(1).toFixed(1)}" cy="${py(1 / xVal).toFixed(1)}" r="${xr.toFixed(1)}" fill="none" stroke="var(--grid)" stroke-width="0.8"/>`,
      `<circle cx="${px(1).toFixed(1)}" cy="${py(-1 / xVal).toFixed(1)}" r="${xr.toFixed(1)}" fill="none" stroke="var(--grid)" stroke-width="0.8"/>`
    );
  }
  for (const rVal of [0.5, 1, 2]) {
    const lx = px((rVal - 1) / (rVal + 1));
    parts.push(
      `<text x="${lx.toFixed(1)}" y="${(cy + 11).toFixed(1)}" text-anchor="middle" fill="var(--t3)" font-size="9" font-family="var(--font-mono)">${rVal}</text>`
    );
  }
  // VSWR = 2 circle
  parts.push(
    `<circle cx="${cx}" cy="${cy}" r="${(scale / 3).toFixed(1)}" fill="none" stroke="var(--copper-dim)" stroke-width="1.1" stroke-dasharray="4 3"/>`
  );
  // Optional constant-Q arcs
  if (overlays && overlays.showQ) {
    for (const qVal of [0.5, 1, 2, 5]) {
      const rq = Math.sqrt(1 + 1 / (qVal * qVal)) * scale;
      parts.push(
        `<circle cx="${cx}" cy="${py(1 / qVal).toFixed(1)}" r="${rq.toFixed(1)}" fill="none" stroke="var(--int)" stroke-opacity="0.28" stroke-width="0.9" stroke-dasharray="2 3"/>`,
        `<circle cx="${cx}" cy="${py(-1 / qVal).toFixed(1)}" r="${rq.toFixed(1)}" fill="none" stroke="var(--int)" stroke-opacity="0.28" stroke-width="0.9" stroke-dasharray="2 3"/>`
      );
    }
  }
  // Optional 2-port Source/Load Stability Circles at active frequency
  if (overlays && overlays.showStab) {
    if (overlays.stabCircle && overlays.stabCircle.r != null) {
      const sc = overlays.stabCircle;
      parts.push(
        `<circle cx="${px(sc.cx).toFixed(1)}" cy="${py(sc.cy).toFixed(1)}" r="${(sc.r * scale).toFixed(1)}" fill="var(--fail)" fill-opacity="0.08" stroke="var(--fail)" stroke-width="1.3" stroke-dasharray="5 3"/>`
      );
    }
    if (overlays.loadStabCircle && overlays.loadStabCircle.r != null) {
      const lc = overlays.loadStabCircle;
      parts.push(
        `<circle cx="${px(lc.cx).toFixed(1)}" cy="${py(lc.cy).toFixed(1)}" r="${(lc.r * scale).toFixed(1)}" fill="none" stroke="var(--partial)" stroke-width="1.2" stroke-dasharray="3 3"/>`
      );
    }
  }
  // Optional constant-NF circles (+0.2, +0.5, +1.0 dB) at active frequency
  if (overlays && overlays.showNoise && Array.isArray(overlays.noiseCircles)) {
    overlays.noiseCircles.forEach((nc, ni) => {
      if (nc.cf_re == null || nc.cf_im == null || nc.rf == null) return;
      parts.push(
        `<circle cx="${px(nc.cf_re).toFixed(1)}" cy="${py(nc.cf_im).toFixed(1)}" r="${(nc.rf * scale).toFixed(1)}" fill="var(--noise)" fill-opacity="${(0.09 - ni * 0.025).toFixed(3)}" stroke="var(--noise)" stroke-width="1.15"/>`
      );
    });
  }
  if (gOptRe && gOptIm && gOptRe.length) {
    const gp = gOptRe.map((u, i) => `${px(u).toFixed(1)},${py(gOptIm[i]).toFixed(1)}`).join(" ");
    parts.push(
      `<polyline fill="none" stroke="var(--noise)" stroke-width="1.7" stroke-dasharray="3 2" points="${gp}"/>`
    );
  }
  if (re.length) {
    const sp = re.map((u, i) => `${px(u).toFixed(1)},${py(im[i]).toFixed(1)}`).join(" ");
    parts.push(
      `<polyline fill="none" stroke="var(--s11)" stroke-width="2" stroke-linejoin="round" points="${sp}"/>`,
      `<circle cx="${px(re[0]).toFixed(1)}" cy="${py(im[0]).toFixed(1)}" r="3.2" fill="var(--pass)"/>`,
      `<circle cx="${px(re[re.length - 1]).toFixed(1)}" cy="${py(im[im.length - 1]).toFixed(1)}" r="3.2" fill="var(--s22)"/>`
    );
  }
  markers.forEach((mk, mi) => {
    if (mk == null || mk < 0 || mk >= re.length) return;
    const col = mi === 0 ? "var(--copper)" : "var(--pass)";
    parts.push(
      `<circle cx="${px(re[mk]).toFixed(1)}" cy="${py(im[mk]).toFixed(1)}" r="4.5" fill="${col}" stroke="var(--plot)" stroke-width="1.4"/>`
    );
  });
  if (cursorIdx != null && cursorIdx >= 0 && cursorIdx < re.length) {
    parts.push(
      `<circle cx="${px(re[cursorIdx]).toFixed(1)}" cy="${py(im[cursorIdx]).toFixed(1)}" r="4" fill="var(--fail)" stroke="var(--plot)" stroke-width="1.4"/>`
    );
  }
  if (probePoint && Number.isFinite(probePoint.re) && Number.isFinite(probePoint.im)) {
    const ppx = px(probePoint.re);
    const ppy = py(probePoint.im);
    parts.push(
      `<line x1="${(ppx - 8).toFixed(1)}" y1="${ppy.toFixed(1)}" x2="${(ppx + 8).toFixed(1)}" y2="${ppy.toFixed(1)}" stroke="var(--copper)" stroke-width="1.5"/>`,
      `<line x1="${ppx.toFixed(1)}" y1="${(ppy - 8).toFixed(1)}" x2="${ppx.toFixed(1)}" y2="${(ppy + 8).toFixed(1)}" stroke="var(--copper)" stroke-width="1.5"/>`,
      `<circle cx="${ppx.toFixed(1)}" cy="${ppy.toFixed(1)}" r="4.5" fill="none" stroke="var(--copper)" stroke-width="1.6"/>`
    );
  }
  parts.push(`</g>`);
  const tag = zoomMax < 1 ? `|Γ| ≤ ${zoomMax.toFixed(2)} (Zoom)` : `|Γ| ≤ 1.00 (Full)`;
  parts.push(
    `<text x="${cx}" y="${size - 9}" text-anchor="middle" fill="var(--t3)" font-size="10" font-family="var(--font-mono)">${esc(tag)} · VSWR=2</text>`,
    `</svg>`
  );
  return parts.join("");
}

/**
 * TDR step impedance Z(t) SVG with 50 Ω reference and min/max discontinuity readout.
 */
export function renderTdrSvg(opts) {
  const { tPs = [], zOhm = [], zRef = 50, width = 920, height = 240 } = opts;
  if (!tPs.length || !zOhm.length) {
    return `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">
      <rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>
      <text x="${width / 2}" y="${height / 2}" text-anchor="middle" fill="var(--t3)" font-size="12">TDR unavailable (&lt; 8 freq pts)</text>
    </svg>`;
  }
  const pl = 56;
  const pr = 22;
  const pt = 26;
  const pb = 42;
  const pw = width - pl - pr;
  const ph = height - pt - pb;
  const t0 = tPs[0];
  const t1 = tPs[tPs.length - 1];
  const zMinRaw = Math.min(...zOhm);
  const zMaxRaw = Math.max(...zOhm);
  const zMin = Math.max(0, Math.min(20, zMinRaw - 6));
  const zMax = Math.max(100, Math.min(210, zMaxRaw + 8));
  const tx = (t) => pl + ((t - t0) / Math.max(t1 - t0, 1e-6)) * pw;
  const ty = (z) => pt + ((zMax - z) / Math.max(zMax - zMin, 1)) * ph;

  const parts = [
    `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>`,
  ];
  for (const zv of niceTicks(zMin, zMax, 5)) {
    const yy = ty(zv);
    parts.push(
      `<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${pl + pw}" y2="${yy.toFixed(1)}" stroke="var(--grid-major)" stroke-width="1"/>`,
      `<text x="${pl - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">${esc(fmtTick(zv))}</text>`
    );
  }
  for (const tv of niceTicks(t0, t1, 7)) {
    parts.push(
      `<line x1="${tx(tv).toFixed(1)}" y1="${pt}" x2="${tx(tv).toFixed(1)}" y2="${pt + ph}" stroke="var(--grid)" stroke-width="1"/>`,
      `<text x="${tx(tv).toFixed(1)}" y="${pt + ph + 15}" text-anchor="middle" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">${esc(fmtTick(tv))}</text>`
    );
  }
  const refY = ty(zRef);
  const pts = zOhm.map((z, i) => `${tx(tPs[i]).toFixed(1)},${ty(z).toFixed(1)}`).join(" ");
  parts.push(
    `<line x1="${pl}" y1="${(pt + ph).toFixed(1)}" x2="${pl + pw}" y2="${(pt + ph).toFixed(1)}" stroke="var(--border-strong)" stroke-width="1"/>`,
    `<line x1="${pl}" y1="${refY.toFixed(1)}" x2="${pl + pw}" y2="${refY.toFixed(1)}" stroke="var(--copper)" stroke-width="1.2" stroke-dasharray="5 3"/>`,
    `<polyline fill="none" stroke="var(--s31)" stroke-width="2" stroke-linejoin="round" points="${pts}"/>`,
    `<text x="${pl + pw}" y="${pt - 8}" text-anchor="end" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">Z_min=${zMinRaw.toFixed(1)} Ω · Z_max=${zMaxRaw.toFixed(1)} Ω · Z0=${zRef} Ω</text>`,
    `<text x="${pl - 8}" y="${pt - 8}" text-anchor="end" fill="var(--t2)" font-size="10" font-family="var(--font-mono)">Ω</text>`,
    `<text x="${pl + pw}" y="${height - 6}" text-anchor="end" fill="var(--t2)" font-size="10" font-family="var(--font-mono)">ps</text>`,
    `</svg>`
  );
  return parts.join("");
}

function interpY(xs, ys, targetX) {
  if (targetX <= xs[0]) return ys[0];
  if (targetX >= xs[xs.length - 1]) return ys[xs.length - 1];
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= targetX) lo = mid;
    else hi = mid;
  }
  const frac = (targetX - xs[lo]) / Math.max(xs[hi] - xs[lo], 1e-12);
  return ys[lo] + frac * (ys[hi] - ys[lo]);
}

export function buildInterpolatedDiff(baseCharts, candCharts, preferredPair = null) {
  const bx = baseCharts.freq_ghz || [];
  const cx = candCharts.freq_ghz || [];
  const bp = baseCharts.pairs || {};
  const cp = candCharts.pairs || {};
  const pickSeries = (ch, pairs, key) => {
    if (pairs[key] && Array.isArray(pairs[key].mag_db)) return pairs[key].mag_db;
    if (key === "S21" && Array.isArray(ch.s21_db)) return ch.s21_db;
    if (key === "S11" && Array.isArray(ch.s11_db)) return ch.s11_db;
    return null;
  };
  const order = preferredPair ? [preferredPair, "S21", "S11", "S12", "S22"] : ["S21", "S11", "S12", "S22"];
  let pair = order[0];
  let bArr = null;
  let cArr = null;
  for (const key of order) {
    const ba = pickSeries(baseCharts, bp, key);
    const ca = pickSeries(candCharts, cp, key);
    if (ba && ca) {
      pair = key;
      bArr = ba;
      cArr = ca;
      break;
    }
  }
  if (!bArr || !cArr || !bx.length || !cx.length) return null;
  const fLo = Math.max(bx[0], cx[0]);
  const fHi = Math.min(bx[bx.length - 1], cx[cx.length - 1]);
  if (fLo >= fHi) return null;
  const n = Math.min(200, Math.max(24, bx.length));
  const grid = [];
  const baseY = [];
  const candY = [];
  const deltaY = [];
  let maxAbs = 0;
  let sumSq = 0;
  for (let i = 0; i < n; i++) {
    const f = fLo + (i / (n - 1)) * (fHi - fLo);
    const yb = interpY(bx, bArr, f);
    const yc = interpY(cx, cArr, f);
    const d = yc - yb;
    grid.push(f);
    baseY.push(yb);
    candY.push(yc);
    deltaY.push(d);
    if (Math.abs(d) > maxAbs) maxAbs = Math.abs(d);
    sumSq += d * d;
  }
  return { pair, freqGhz: grid, baseY, candY, deltaY, fLo, fHi, maxAbs, rms: Math.sqrt(sumSq / n) };
}

/**
 * Pareto trade-off curve SVG supporting multi-series `{ x, series: [{ name, y }] }`.
 */
export function renderParetoSvg(curve, width = 760, height = 248, designStatus = null) {
  const xs = (curve && curve.x) || [];
  const rawSeries =
    curve && Array.isArray(curve.series) && curve.series.length
      ? curve.series
      : curve && Array.isArray(curve.y) && curve.y.length
        ? [{ name: curve.y_label || "Limit", y: curve.y }]
        : [];
  if (!xs.length || !rawSeries.length) {
    return `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">
      <rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>
    </svg>`;
  }
  const palette = ["var(--copper)", "var(--s21)", "var(--pass)", "var(--fail)"];
  const dp = curve && curve.design_point && Number.isFinite(curve.design_point.x) && Number.isFinite(curve.design_point.y)
    ? curve.design_point
    : null;
  const pl = 68;
  const pr = 24;
  const pt = rawSeries.length > 1 ? 44 : 34;
  const pb = 46;
  const pw = width - pl - pr;
  const ph = height - pt - pb;
  let xMin = Math.min(...xs);
  let xMax = Math.max(...xs);
  let yMin = Infinity;
  let yMax = -Infinity;
  rawSeries.forEach((s) => {
    (s.y || []).forEach((v) => {
      if (Number.isFinite(v)) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    });
  });
  if (dp) {
    if (dp.x >= xMin * 0.8 && dp.x <= xMax * 1.2) {
      xMin = Math.min(xMin, dp.x);
      xMax = Math.max(xMax, dp.x);
    }
    yMin = Math.min(yMin, dp.y);
    yMax = Math.max(yMax, dp.y);
  }
  if (!Number.isFinite(yMin)) {
    yMin = 0;
    yMax = 1;
  }
  if (yMax - yMin < 1e-6) {
    yMin -= 1;
    yMax += 1;
  }
  const yPad = (yMax - yMin) * 0.1;
  yMin -= yPad;
  yMax += yPad;
  const tx = (v) => pl + ((v - xMin) / Math.max(xMax - xMin, 1e-9)) * pw;
  const ty = (v) => pt + ((yMax - v) / Math.max(yMax - yMin, 1e-9)) * ph;

  const parts = [
    `<svg class="rf-plot-svg" viewBox="0 0 ${width} ${height}">`,
    `<rect x="0" y="0" width="${width}" height="${height}" fill="var(--plot)"/>`,
  ];
  for (const yv of niceTicks(yMin, yMax, 5)) {
    const yy = ty(yv);
    parts.push(
      `<line x1="${pl}" y1="${yy.toFixed(1)}" x2="${pl + pw}" y2="${yy.toFixed(1)}" stroke="var(--grid-major)" stroke-width="1"/>`,
      `<text x="${pl - 8}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">${esc(fmtTick(yv))}</text>`
    );
  }
  for (const xv of niceTicks(xMin, xMax, 6)) {
    const xx = tx(xv);
    parts.push(
      `<line x1="${xx.toFixed(1)}" y1="${pt}" x2="${xx.toFixed(1)}" y2="${pt + ph}" stroke="var(--grid)" stroke-width="1"/>`,
      `<text x="${xx.toFixed(1)}" y="${pt + ph + 15}" text-anchor="middle" fill="var(--t3)" font-size="10.5" font-family="var(--font-mono)">${esc(fmtTick(xv))}</text>`
    );
  }
  parts.push(
    `<line x1="${pl}" y1="${(pt + ph).toFixed(1)}" x2="${pl + pw}" y2="${(pt + ph).toFixed(1)}" stroke="var(--border-strong)" stroke-width="1"/>`
  );
  rawSeries.forEach((s, si) => {
    const ys = s.y || [];
    const col = palette[si % palette.length];
    const pts = [];
    for (let i = 0; i < Math.min(xs.length, ys.length); i++) {
      if (Number.isFinite(ys[i])) pts.push(`${tx(xs[i]).toFixed(1)},${ty(ys[i]).toFixed(1)}`);
    }
    if (!pts.length) return;
    if (si === 0) {
      const area = `${tx(xs[0]).toFixed(1)},${pt + ph} ${pts.join(" ")} ${tx(xs[Math.min(xs.length, ys.length) - 1]).toFixed(1)},${pt + ph}`;
      parts.push(`<polygon points="${area}" fill="${col}" fill-opacity="0.09"/>`);
    }
    const dash = si > 0 ? ' stroke-dasharray="5 3"' : "";
    parts.push(
      `<polyline fill="none" stroke="${col}" stroke-width="2.2" stroke-linejoin="round"${dash} points="${pts.join(" ")}"/>`
    );
  });
  // Multi-series legend row
  if (rawSeries.length > 1) {
    let lx = pl;
    rawSeries.forEach((s, si) => {
      const col = palette[si % palette.length];
      parts.push(
        `<line x1="${lx}" y1="31" x2="${lx + 14}" y2="31" stroke="${col}" stroke-width="2.2"/>`,
        `<text x="${lx + 19}" y="34" fill="var(--t2)" font-size="10" font-family="var(--font-mono)">${esc(s.name || "")}</text>`
      );
      lx += Math.max(85, String(s.name || "").length * 7 + 34);
    });
  }
  // Glowing user design point reticle
  if (dp && dp.x >= xMin && dp.x <= xMax) {
    const dpx = tx(dp.x);
    const dpy = ty(dp.y);
    const dCol = designStatus === "FAIL" ? "var(--fail)" : designStatus === "PASS" ? "var(--pass)" : "var(--int)";
    const alignEnd = dpx > pl + pw * 0.72;
    parts.push(
      `<line x1="${dpx.toFixed(1)}" y1="${pt}" x2="${dpx.toFixed(1)}" y2="${pt + ph}" stroke="${dCol}" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="3 3"/>`,
      `<line x1="${pl}" y1="${dpy.toFixed(1)}" x2="${pl + pw}" y2="${dpy.toFixed(1)}" stroke="${dCol}" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="3 3"/>`,
      `<circle cx="${dpx.toFixed(1)}" cy="${dpy.toFixed(1)}" r="9" fill="${dCol}" fill-opacity="0.20"/>`,
      `<circle cx="${dpx.toFixed(1)}" cy="${dpy.toFixed(1)}" r="4.5" fill="${dCol}" stroke="var(--plot)" stroke-width="1.6"/>`,
      `<text x="${(alignEnd ? dpx - 9 : dpx + 9).toFixed(1)}" y="${(dpy - 8).toFixed(1)}" text-anchor="${alignEnd ? "end" : "start"}" fill="${dCol}" font-size="10.5" font-weight="700" font-family="var(--font-mono)" style="stroke:var(--plot);stroke-width:3;paint-order:stroke">${esc(dp.label || "Design")}</text>`
    );
  }
  parts.push(
    `<text x="${pl}" y="17" text-anchor="start" fill="var(--t2)" font-size="10.5" font-family="var(--font-mono)">${esc(curve.y_label || "")}</text>`,
    `<text x="${pl + pw}" y="17" text-anchor="end" fill="var(--copper)" font-size="11" font-weight="600">${esc(curve.annotation || curve.title || "")}</text>`,
    `<text x="${pl + pw / 2}" y="${height - 8}" text-anchor="middle" fill="var(--t2)" font-size="10.5" font-family="var(--font-mono)">${esc(curve.x_label || "")}</text>`,
    `</svg>`
  );
  return parts.join("");
}
