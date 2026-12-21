/* rfauto · Contract v2.0.0 — Inspect View (Memory Trace, Smith Probe, S-Matrix Grid, L-Match) */

import { postJson } from "./api.js";
import {
  computeImpedanceReadout,
  renderLMatchSmithSvg,
  renderSMatrixGridHtml,
  renderStabilityGainSvg,
} from "./bench_tools.js";
import {
  $,
  checkLabel,
  esc,
  localizeCheckMsg,
  localizeRca,
  state,
  stCls,
  stTxt,
  t,
  toast,
} from "./state.js";
import { renderSmithSvg, renderSplotSvg, renderTdrSvg, traceColorVar } from "./viz.js";

function getActiveSeries() {
  const ch = state.charts;
  if (!ch) return { traces: [], yLabel: "dB" };
  if (state.mode === "mixed_mode" && ch.mixed_mode) {
    const mm = ch.mixed_mode;
    const out = [];
    [
      ["SDD11", "sdd11_db"],
      ["SDD21", "sdd21_db"],
      ["SCD21", "scd21_db"],
      ["SDD22", "sdd22_db"],
    ].forEach(([lbl, key]) => {
      if (Array.isArray(mm[key]) && mm[key].length) {
        out.push({ name: lbl, color: traceColorVar(lbl), y: mm[key] });
      }
    });
    return { traces: out, yLabel: "dB" };
  }
  const pairs = ch.pairs || {};
  const field = state.mode;
  const yLabel =
    field === "phase_deg"
      ? "deg"
      : field === "gd_ns"
        ? "ns"
        : field === "vswr"
          ? "VSWR"
          : "dB";
  const out = [];
  Object.keys(pairs).forEach((name) => {
    const arr = pairs[name]?.[field];
    if (Array.isArray(arr) && arr.length) {
      out.push({ name, color: traceColorVar(name), y: arr });
    }
  });
  return { traces: out, yLabel };
}

function activeSmithIndex() {
  if (state.cursorIdx != null) return state.cursorIdx;
  if (state.markers.length) return state.markers[0];
  return 0;
}

export function renderSmithProbeBox() {
  const el = $("smithProbeBox");
  if (!el) return;
  if (!state.smithProbe) {
    el.textContent = t("smith_probe_idle");
    return;
  }
  const ch = state.charts;
  const idx = activeSmithIndex();
  const fGhz = ch && ch.freq_ghz && ch.freq_ghz[idx] != null ? ch.freq_ghz[idx] : 1.0;
  const ro = computeImpedanceReadout(state.smithProbe.re, state.smithProbe.im, fGhz, 50);
  if (!ro) return;
  const sign = ro.zIm >= 0 ? "+" : "-";
  const vStr = Number.isFinite(ro.vswr) ? ro.vswr.toFixed(2) : "∞";
  el.textContent =
    `Probe @ ${fGhz.toFixed(2)} GHz: Z = ${ro.zRe.toFixed(1)} ${sign} j${Math.abs(ro.zIm).toFixed(1)} Ω · ` +
    `|Γ|=${ro.mag.toFixed(3)}∠${ro.angDeg.toFixed(0)}° · VSWR ${vStr} · ${ro.eqLabel}`;
}

export function renderImpedanceBox() {
  const el = $("smithImpBox");
  const ch = state.charts;
  if (!el || !ch || !ch.s11_re || !ch.s11_re.length) {
    if (el) el.textContent = "—";
    return;
  }
  const idx = Math.min(ch.s11_re.length - 1, activeSmithIndex());
  const ro = computeImpedanceReadout(ch.s11_re[idx], ch.s11_im[idx], ch.freq_ghz[idx], 50);
  if (!ro) {
    el.textContent = "—";
    return;
  }
  const sign = ro.zIm >= 0 ? "+" : "-";
  const vStr = Number.isFinite(ro.vswr) ? ro.vswr.toFixed(2) : "∞";
  el.textContent =
    `S11 @ ${ch.freq_ghz[idx].toFixed(3)} GHz: ${ro.zRe.toFixed(1)} ${sign} j${Math.abs(ro.zIm).toFixed(1)} Ω | ` +
    `RL=${ro.rlDb.toFixed(1)} dB | VSWR=${vStr} | ${ro.eqLabel}`;
}

function buildSmithOverlays() {
  const ch = state.charts;
  if (!ch) return null;
  const idx = activeSmithIndex();
  const tp = ch.two_port;
  const out = {
    showStab: state.ovlStab,
    showNoise: state.ovlNoise,
    showQ: state.ovlQ,
    stabCircle: null,
    loadStabCircle: null,
    noiseCircles: null,
  };
  if (tp && tp.stability_circles) {
    const sc = tp.stability_circles;
    if (sc.rs && sc.rs[idx] != null) {
      out.stabCircle = { cx: sc.cs_re[idx], cy: sc.cs_im[idx], r: sc.rs[idx] };
    }
    if (sc.rl && sc.rl[idx] != null) {
      out.loadStabCircle = { cx: sc.cl_re[idx], cy: sc.cl_im[idx], r: sc.rl[idx] };
    }
  }
  if (Array.isArray(ch.noise_circles) && ch.noise_circles[idx]) {
    out.noiseCircles = ch.noise_circles[idx];
  }
  return out;
}

export function renderSmithOnly() {
  const host = $("smithHost");
  const ch = state.charts;
  if (!host || !ch) return;
  host.innerHTML = renderSmithSvg({
    re: ch.s11_re || [],
    im: ch.s11_im || [],
    gOptRe: ch.gamma_opt_re || null,
    gOptIm: ch.gamma_opt_im || null,
    cursorIdx: state.cursorIdx,
    markers: state.markers,
    probePoint: state.smithProbe,
    autoZoom: state.smithAutoZoom,
    size: 300,
    overlays: buildSmithOverlays(),
  });
  const svg = host.querySelector(".js-smith-svg");
  if (svg) {
    svg.addEventListener("click", (e) => {
      const rect = svg.getBoundingClientRect();
      const vb = svg.viewBox.baseVal;
      const sx = ((e.clientX - rect.left) / rect.width) * vb.width;
      const sy = ((e.clientY - rect.top) / rect.height) * vb.height;
      const cx = Number(svg.getAttribute("data-cx"));
      const cy = Number(svg.getAttribute("data-cy"));
      const scale = Number(svg.getAttribute("data-scale"));
      const maxR = Number(svg.getAttribute("data-r"));
      if (Math.hypot(sx - cx, sy - cy) > maxR * 1.04) return;
      let re = (sx - cx) / scale;
      let im = (cy - sy) / scale;
      const mag = Math.hypot(re, im);
      if (mag > 0.999) {
        re /= mag / 0.999;
        im /= mag / 0.999;
      }
      state.smithProbe = { re, im };
      renderSmithOnly();
      renderSmithProbeBox();
    });
  }
  renderImpedanceBox();
  renderSmithProbeBox();
}

export function renderSideReadouts() {
  const list = $("sideReadoutList");
  const ch = state.charts;
  if (!list || !ch) return;
  const { traces, yLabel } = getActiveSeries();
  const idx = state.cursorIdx != null ? state.cursorIdx : state.markers[0] ?? 0;
  list.innerHTML = traces
    .filter((tr) => !state.hiddenTraces.has(tr.name))
    .slice(0, 6)
    .map((tr) => {
      const cur = tr.y[idx];
      const valid = tr.y.filter((v) => Number.isFinite(v));
      const mn = valid.length ? Math.min(...valid) : 0;
      const mx = valid.length ? Math.max(...valid) : 0;
      return (
        `<div class="nx-side-row">` +
        `<span class="nx-side-row__dot" style="background:${tr.color}"></span>` +
        `<b class="rf-num">${esc(tr.name)}</b>` +
        `<span class="rf-num" style="margin-left:auto">${Number.isFinite(cur) ? cur.toFixed(2) : "—"} ${esc(yLabel)}</span>` +
        `<small class="rf-num">${mn.toFixed(1)}..${mx.toFixed(1)}</small></div>`
      );
    })
    .join("");
}

function updateCursorReadout() {
  const ch = state.charts;
  if (!ch || !ch.freq_ghz.length) return;
  const { traces, yLabel } = getActiveSeries();
  const vis = traces.filter((tr) => !state.hiddenTraces.has(tr.name));
  const hint = $("splotHintReadout");
  const box = $("sideMarkerBox");
  const ri = $("riReadout");
  if (state.cursorIdx != null) {
    const f = ch.freq_ghz[state.cursorIdx];
    const parts = vis.slice(0, 3).map((tr) => `${tr.name}=${Number(tr.y[state.cursorIdx]).toFixed(2)}`);
    if (hint) hint.textContent = `${f.toFixed(3)} GHz · ${parts.join("  ")} ${yLabel}`;
  } else if (hint) {
    hint.textContent = state.memoryTrace ? `Mem: ${state.memoryTrace.name} (dashed)` : "";
  }
  if (state.markers.length === 2 && vis.length) {
    const [m1, m2] = state.markers;
    const f1 = ch.freq_ghz[m1];
    const f2 = ch.freq_ghz[m2];
    const t0 = vis[0];
    const d1 = t0.y[m1];
    const d2 = t0.y[m2];
    const txt =
      `M1: ${f1.toFixed(3)} GHz (${d1.toFixed(2)} ${yLabel})\n` +
      `M2: ${f2.toFixed(3)} GHz (${d2.toFixed(2)} ${yLabel})\n` +
      `Δf: ${(f2 - f1).toFixed(3)} GHz · Δ${t0.name}: ${(d2 - d1).toFixed(2)} ${yLabel}`;
    if (box) box.textContent = txt;
    if (ri) ri.textContent = txt;
  } else if (state.markers.length === 1 && vis.length) {
    const m1 = state.markers[0];
    const t0 = vis[0];
    const txt = `M1: ${ch.freq_ghz[m1].toFixed(3)} GHz · ${t0.name}=${t0.y[m1].toFixed(2)} ${yLabel}`;
    if (box) box.textContent = txt;
    if (ri) ri.textContent = txt;
  } else if (box) {
    box.textContent = t("no_marker_hint");
  }
}

export function renderSMatrixTab() {
  const host = $("smatrixHost");
  const ch = state.charts;
  if (!host) return;
  if (!ch || !ch.matrix_grid) {
    host.innerHTML = `<div class="rf-empty--inline"><span>—</span></div>`;
    return;
  }
  host.innerHTML = renderSMatrixGridHtml(ch.matrix_grid, state.smatrixPair);
  host.querySelectorAll("[data-smat-pair]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pair = btn.getAttribute("data-smat-pair");
      state.smatrixPair = pair;
      if (state.mode !== "mag_db") {
        state.mode = "mag_db";
        document.querySelectorAll("#modeSeg [data-mode]").forEach((b) => {
          b.setAttribute("aria-pressed", String(b.getAttribute("data-mode") === "mag_db"));
        });
      }
      // Spotlight clicked pair (show only clicked pair if multiple exist)
      const allNames = Object.keys(ch.pairs || {});
      if (allNames.includes(pair)) {
        state.hiddenTraces = new Set(allNames.filter((n) => n !== pair));
      }
      renderSMatrixTab();
      renderInspectPlots();
      const deck = $("inspectDeck");
      if (deck) deck.scrollIntoView({ behavior: "smooth", block: "nearest" });
    });
  });
}

function wireSplotInteractions(host, freqs) {
  const svg = host.querySelector("svg.rf-plot-svg");
  if (!svg || !freqs.length) return;
  const pl = Number(svg.getAttribute("data-pl"));
  const pr = Number(svg.getAttribute("data-pr"));
  const w = Number(svg.getAttribute("data-w"));
  const lo = Number(svg.getAttribute("data-lo"));
  const hi = Number(svg.getAttribute("data-hi"));
  const pw = w - pl - pr;
  let dragStart = null;
  let didDrag = false;
  const boxEl = svg.querySelector(".js-zoom-box");

  const clientToIdx = (clientX) => {
    const rect = svg.getBoundingClientRect();
    const sx = ((clientX - rect.left) / rect.width) * w;
    const frac = Math.max(0, Math.min(1, (sx - pl) / pw));
    return { sx, idx: Math.round(lo + frac * (hi - lo)) };
  };

  svg.addEventListener("pointerdown", (e) => {
    dragStart = clientToIdx(e.clientX);
    didDrag = false;
  });
  svg.addEventListener("pointermove", (e) => {
    const pt = clientToIdx(e.clientX);
    if (dragStart && Math.abs(pt.sx - dragStart.sx) > 8 && boxEl) {
      didDrag = true;
      boxEl.setAttribute("x", String(Math.min(dragStart.sx, pt.sx)));
      boxEl.setAttribute("width", String(Math.abs(pt.sx - dragStart.sx)));
      boxEl.setAttribute("visibility", "visible");
      return;
    }
    state.cursorIdx = pt.idx;
    updateCursorReadout();
    renderSideReadouts();
    renderSmithOnly();
  });
  svg.addEventListener("pointerup", (e) => {
    const pt = clientToIdx(e.clientX);
    if (boxEl) boxEl.setAttribute("visibility", "hidden");
    if (dragStart && didDrag) {
      const a = Math.min(dragStart.idx, pt.idx);
      const b = Math.max(dragStart.idx, pt.idx);
      if (b - a >= 3) state.zoomRange = [a, b];
      dragStart = null;
      renderInspectPlots();
      return;
    }
    dragStart = null;
    if (state.markers.length >= 2) state.markers = [pt.idx];
    else state.markers = [...state.markers, pt.idx];
    renderInspectPlots();
  });
  svg.addEventListener("dblclick", () => {
    state.zoomRange = null;
    renderInspectPlots();
  });
}

export function renderInspectPlots() {
  const ch = state.charts;
  if (!ch) return;
  const { traces, yLabel } = getActiveSeries();
  const vis = traces.filter((tr) => !state.hiddenTraces.has(tr.name));

  // Trace legend chips
  const leg = $("traceLegend");
  if (leg) {
    leg.innerHTML = traces
      .map((tr) => {
        const off = state.hiddenTraces.has(tr.name);
        return (
          `<button type="button" class="rf-chip rf-chip--trace" data-trace-toggle="${esc(tr.name)}" aria-pressed="${!off}">` +
          `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${tr.color};margin-right:4px"></span>` +
          `${esc(tr.name)}</button>`
        );
      })
      .join("");
    leg.querySelectorAll("[data-trace-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nm = btn.getAttribute("data-trace-toggle");
        if (state.hiddenTraces.has(nm)) state.hiddenTraces.delete(nm);
        else if (vis.length > 1) state.hiddenTraces.add(nm);
        renderInspectPlots();
      });
    });
  }

  // Toggle mixed-mode button visibility
  const mmBtn = document.querySelector('#modeSeg [data-mode="mixed_mode"]');
  if (mmBtn) mmBtn.hidden = !ch.mixed_mode;

  // Update pin-memory button label
  const memBtn = $("pinMemBtn");
  if (memBtn) {
    memBtn.textContent = state.memoryTrace ? t("btn_clear_mem") : t("btn_pin_mem");
    memBtn.classList.toggle("rf-btn--copper", Boolean(state.memoryTrace));
  }

  const host = $("splotHost");
  host.innerHTML = renderSplotSvg({
    freqGhz: ch.freq_ghz || [],
    traces: vis,
    memory: state.memoryTrace,
    masks: ch.masks || [],
    yLabel,
    zoomRange: state.zoomRange,
    cursorIdx: state.cursorIdx,
    markers: state.markers,
    splitPanes: state.splitPanes,
    width: 740,
    height: 330,
  });
  wireSplotInteractions(host, ch.freq_ghz || []);
  renderSideReadouts();
  updateCursorReadout();
  renderSmithOnly();

  // TDR tab
  const tdrHost = $("tdrHost");
  if (tdrHost) {
    tdrHost.innerHTML = renderTdrSvg({
      tPs: ch.tdr_ps || [],
      zOhm: ch.tdr_z_ohm || [],
      zRef: 50,
    });
  }

  // Stability / Gain tab
  const sgHost = $("stabGainHost");
  if (sgHost) {
    sgHost.innerHTML = ch.two_port
      ? renderStabilityGainSvg(ch.freq_ghz || [], ch.two_port, ch.noise || null)
      : `<div class="rf-empty--inline"><span>${esc(t("stab_na"))}</span></div>`;
  }

  renderSMatrixTab();
}

function renderMarginGauge(margin, status) {
  if (margin == null || !Number.isFinite(Number(margin))) {
    return `<span class="rf-card__sub">—</span>`;
  }
  const m = Number(margin);
  const pct = Math.min(50, Math.abs(m) * 40);
  const left = m >= 0 ? 50 : 50 - pct;
  const col =
    status === "FAIL" ? "var(--fail)" : status === "WARN" ? "var(--partial)" : "var(--pass)";
  return (
    `<div class="rf-gauge">` +
    `<div class="rf-gauge__track">` +
    `<div class="rf-gauge__mid"></div>` +
    `<div class="rf-gauge__fill" style="left:${left.toFixed(1)}%;width:${Math.max(2, pct).toFixed(1)}%;background:${col}"></div>` +
    `</div>` +
    `<span class="rf-gauge__val">${m >= 0 ? "+" : ""}${m.toFixed(3)}</span>` +
    `</div>`
  );
}

export function renderInspectChecks() {
  const rep = state.report;
  if (!rep) return;
  const pill = $("inspectStatusPill");
  if (pill) {
    pill.innerHTML = `<span class="rf-badge rf-badge--${stCls(rep.overall_status)}">${esc(stTxt(rep.overall_status))}</span>`;
  }
  const causes = (rep.metadata && rep.metadata.root_causes) || [];
  const rcaBody = $("rcaBody");
  if (rcaBody) {
    rcaBody.innerHTML = causes.length
      ? causes
          .map((c) => {
            const loc = localizeRca(c);
            const cls =
              c.severity === "high" ? " nx-rca--high" : c.severity === "info" ? " nx-rca--info" : "";
            const acts = (loc.actions || []).map((a) => `<li>${esc(a)}</li>`).join("");
            const ev = c.evidence ? `<div class="nx-rca__ev">${esc(c.evidence)}</div>` : "";
            return (
              `<div class="nx-rca${cls}">` +
              `<div class="nx-rca__head">${esc(loc.summary)}</div>` +
              `${ev}` +
              `${acts ? `<ul class="nx-rca__act">${acts}</ul>` : ""}` +
              `</div>`
            );
          })
          .join("")
      : "";
  }
  const rows = (rep.results || []).filter(
    (r) => state.checkFilter === "ALL" || String(r.status).toUpperCase() === state.checkFilter
  );
  $("checksTableWrap").innerHTML =
    `<table class="rf-table"><thead><tr>` +
    `<th>${esc(t("th_rule"))}</th><th>${esc(t("th_status"))}</th>` +
    `<th>${esc(t("th_margin"))}</th><th>${esc(t("th_detail"))}</th>` +
    `</tr></thead><tbody>` +
    rows
      .map(
        (r) =>
          `<tr><td><b>${esc(checkLabel(r.rule_id))}</b><div class="rf-card__sub rf-num">${esc(r.rule_id)}</div></td>` +
          `<td><span class="rf-badge rf-badge--${stCls(r.status)}">${esc(stTxt(r.status))}</span></td>` +
          `<td>${renderMarginGauge(r.margin, String(r.status || "").toUpperCase())}</td>` +
          `<td style="color:var(--t2)">${esc(localizeCheckMsg(r))}</td></tr>`
      )
      .join("") +
    `</tbody></table>`;
  $("inspectJsonPre").textContent = JSON.stringify(rep, null, 2);
}

export function renderLMatchResult() {
  const res = state.lmatchResp;
  const stEl = $("lmatchStatus");
  const solsEl = $("lmatchSols");
  const plotsEl = $("lmatchPlots");
  if (!res || !stEl) return;
  if (!res.feasible || !res.solutions || !res.solutions.length) {
    stEl.innerHTML = `<div class="rf-verdict rf-verdict--warn"><span class="rf-verdict__dot"></span><div class="rf-verdict__body">${esc(res.reason || "No L-match solution")}</div></div>`;
    solsEl.innerHTML = "";
    plotsEl.hidden = true;
    return;
  }
  const idx = Math.min(state.lmatchSolIdx, res.solutions.length - 1);
  const sol = res.solutions[idx] || res.solutions[0];
  const zIm = Number(res.z_load_im_ohm || 0);
  const zStr = `${Number(res.z_load_re_ohm).toFixed(2)} ${zIm >= 0 ? "+" : "−"} j${Math.abs(zIm).toFixed(2)} Ω`;
  stEl.innerHTML =
    `<div class="nx-banner nx-banner--ok" style="margin-bottom:12px">` +
    `<span class="rf-badge rf-badge--ok">Z_L @ ${Number(res.freq_ghz).toFixed(3)} GHz = ${esc(zStr)}</span>` +
    `<span class="rf-num">${esc(t("lm_before"))}: ${Number(res.s11_before_db_at_f0).toFixed(2)} dB → ` +
    `${esc(t("lm_after"))}: <b>${Number(sol.s11_after_db_at_f0).toFixed(1)} dB</b></span>` +
    `</div>`;
  solsEl.innerHTML = res.solutions
    .map((s, i) => {
      const partsList = [s.shunt_at_load, s.series_elem, s.shunt_at_source]
        .filter(Boolean)
        .map((c) => (c === s.series_elem ? `Series ${c.label}` : `Shunt ${c.label}`));
      const title = state.lang === "en" ? s.topology_label_en : s.topology_label_zh;
      return (
        `<button type="button" class="nx-lmatch-sol${i === idx ? " nx-lmatch-sol--on" : ""}" data-lsol="${i}">` +
        `<div class="nx-lmatch-sol__head"><span>${esc(title)}</span><span class="rf-badge rf-badge--int">${esc(s.filter_kind || "")}</span></div>` +
        `<div class="nx-lmatch-sol__parts">${esc(partsList.join("  →  "))}</div>` +
        `<div class="nx-lmatch-sol__meta">${esc(t("lm_q_lbl"))} = ${Number(s.loaded_q).toFixed(2)} · ${esc(t("lm_bw_lbl"))} = ${Number(s.bw_10db_ghz || 0).toFixed(2)} GHz</div>` +
        `</button>`
      );
    })
    .join("");
  solsEl.querySelectorAll("[data-lsol]").forEach((b) => {
    b.addEventListener("click", () => {
      state.lmatchSolIdx = Number(b.getAttribute("data-lsol"));
      renderLMatchResult();
    });
  });
  plotsEl.hidden = false;
  $("lmatchSweepHost").innerHTML = renderSplotSvg({
    freqGhz: res.sweep_freq_ghz || [],
    traces: [
      { name: "Before S11", color: "var(--t3)", y: res.s11_before_db || [], dash: "5 3" },
      { name: "Matched S11", color: "var(--pass)", y: sol.s11_after_db || [] },
    ],
    yLabel: "dB",
    width: 480,
    height: 280,
  });
  $("lmatchSmithHost").innerHTML = renderLMatchSmithSvg(
    state.charts?.s11_re || [],
    state.charts?.s11_im || [],
    res.gamma_load,
    sol,
    300
  );
}

export async function runLMatch() {
  if (!state.inspectPayload) {
    toast(t("toast_need_file"), "warn");
    return;
  }
  const fVal = $("lmatchFreqIn").value.trim();
  const body = { ...state.inspectPayload, z0_ohm: 50.0, port: 1 };
  if (fVal) body.freq_ghz = Number(fVal);
  try {
    state.lmatchResp = await postJson("/api/lmatch", body);
    state.lmatchSolIdx = 0;
    if (state.lmatchResp && state.lmatchResp.freq_ghz != null) {
      $("lmatchFreqIn").value = String(state.lmatchResp.freq_ghz);
    }
    renderLMatchResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}

export function toggleMemoryTrace() {
  if (state.memoryTrace) {
    state.memoryTrace = null;
    toast(t("toast_mem_cleared"));
    renderInspectPlots();
    return;
  }
  const ch = state.charts;
  if (!ch || !ch.pairs) {
    toast(t("toast_need_file"), "warn");
    return;
  }
  const traces = {};
  Object.keys(ch.pairs).forEach((k) => {
    if (Array.isArray(ch.pairs[k].mag_db)) traces[k] = ch.pairs[k].mag_db;
  });
  state.memoryTrace = {
    name: state.inspectName || "Memory",
    freqGhz: ch.freq_ghz || [],
    traces,
  };
  toast(`${t("toast_mem_pinned")}: ${state.memoryTrace.name}`, "ok");
  renderInspectPlots();
}

export async function runDiagnose(payload, label, onAfter) {
  toast(t("toast_loading"));
  try {
    const data = await postJson("/api/diagnose", { ...payload, origin: state.origin });
    state.inspectPayload = payload;
    state.inspectName = label || payload.dataset || payload.filename || "specimen";
    state.charts = data.charts;
    state.report = data.report;
    state.hiddenTraces = new Set();
    state.zoomRange = null;
    state.cursorIdx = null;
    state.markers = [];
    state.smithProbe = null;
    state.smatrixPair = "S11";
    state.lmatchResp = null;
    state.lmatchSolIdx = 0;
    state.mode = "mag_db";
    document.querySelectorAll("#modeSeg [data-mode]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-mode") === "mag_db"));
    });
    state.ovlStab = Boolean(state.charts.two_port && state.report.metadata?.detected_active);
    state.ovlNoise = Boolean(state.charts.noise_circles && state.charts.noise_circles.length);
    if ($("ovlStabBtn")) $("ovlStabBtn").setAttribute("aria-pressed", String(state.ovlStab));
    if ($("ovlNoiseBtn")) $("ovlNoiseBtn").setAttribute("aria-pressed", String(state.ovlNoise));
    $("inspectEmpty").hidden = true;
    $("inspectContent").hidden = false;
    ["toContractBtn", "inspExpHtmlBtn", "inspExpYamlBtn", "expHtmlBtn", "expYamlBtn", "copyJsonBtn"].forEach(
      (id) => {
        if ($(id)) $(id).disabled = false;
      }
    );
    if ($("lmatchFreqIn") && state.charts.freq_ghz?.length) {
      const mid = state.charts.freq_ghz[Math.floor(state.charts.freq_ghz.length / 2)];
      $("lmatchFreqIn").value = mid.toFixed(3);
    }
    renderInspectPlots();
    renderInspectChecks();
    if (onAfter) onAfter();
    toast(t("toast_loaded"), "ok");
  } catch (err) {
    toast(err.message, "fail");
  }
}
