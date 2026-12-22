/* rfauto · Contract v2.0.0 — 40 RF-Bounds Studio, 27 Pareto Curves & Interactive Cascade Builder */

import { postJson } from "./api.js";
import { renderCascadeWaterfallSvg } from "./bench_tools.js";
import { $, esc, fmtNum, state, stCls, stTxt, t, toast } from "./state.js";
import { renderParetoSvg } from "./viz.js";

function _ruleName(b) {
  const map = state.bundle.ruleLabels[b.short_key];
  return map ? map[state.lang] || map.zh : b.short_key;
}

export function renderBoundList() {
  if (!state.catalog) return;
  const q = ($("boundSearch")?.value || "").trim().toLowerCase();
  const list = state.catalog.bounds.filter((b) => {
    if (state.domain !== "all" && b.domain !== state.domain) return false;
    if (!q) return true;
    return (
      b.short_key.toLowerCase().includes(q) ||
      _ruleName(b).toLowerCase().includes(q) ||
      (b.summary || "").toLowerCase().includes(q)
    );
  });
  $("boundList").innerHTML = list
    .map((b) => {
      const act = b.short_key === state.activeBoundKey ? " is-active" : "";
      const star = b.has_pareto ? " ★" : "";
      return (
        `<button type="button" class="rf-rule-item${act}" data-bkey="${esc(b.short_key)}">` +
        `<div class="rf-rule-item__t">${esc(_ruleName(b))}${star}</div>` +
        `<div class="rf-rule-item__k">${esc(b.short_key)} · ${esc(b.domain === "rf_system" ? t("dom_sys") : t("dom_core"))}</div>` +
        `</button>`
      );
    })
    .join("");
  $("boundList")
    .querySelectorAll("[data-bkey]")
    .forEach((btn) => {
      btn.addEventListener("click", () => selectBound(btn.getAttribute("data-bkey")));
    });
  if ($("bKpiTotal")) $("bKpiTotal").textContent = String(state.catalog.bounds_count);
  if ($("bKpiCore")) $("bKpiCore").textContent = String(state.catalog.core_rf_count);
  if ($("bKpiSys")) $("bKpiSys").textContent = String(state.catalog.rf_system_count);
  if ($("bKpiPareto")) $("bKpiPareto").textContent = String(state.catalog.pareto_count ?? 27);
}

let _sliderTimer = null;
export function renderBoundForm(key, curConfig) {
  const fields = state.bundle.ruleForms[key] || [];
  const host = $("boundForm");
  if (!host) return;
  if (!fields.length) {
    host.innerHTML = "";
    return;
  }
  host.innerHTML = fields
    .map((f) => {
      const lbl = state.lang === "zh" ? f.zh : f.en;
      const val = curConfig[f.key] ?? "";
      if (f.type === "select") {
        const opts = (f.options || [])
          .map(
            (o) =>
              `<option value="${esc(o)}"${String(val) === String(o) ? " selected" : ""}>${esc(o)}</option>`
          )
          .join("");
        return `<div class="rf-field"><label class="rf-field__label">${esc(lbl)}</label><select class="rf-select" data-fkey="${esc(f.key)}">${opts}</select></div>`;
      }
      if (f.type === "checkbox") {
        return `<label class="nx-row" style="gap:8px;padding-top:18px;font-size:12.5px"><input type="checkbox" class="rf-input" data-fkey="${esc(f.key)}"${val ? " checked" : ""}>${esc(lbl)}</label>`;
      }
      const itype = f.type === "number" ? "number" : "text";
      const step = f.type === "number" ? ' step="any"' : "";
      const numVal = Number(val);
      const showSlider = f.type === "number" && val !== "" && Number.isFinite(numVal);
      const sMin = numVal < 0 ? numVal * 2 : 0;
      const sMax = numVal === 0 ? 10 : Math.abs(numVal) * 2.5;
      const sStep = Math.max(1e-4, Math.abs(sMax - sMin) / 100);
      return (
        `<div class="rf-field"><label class="rf-field__label">${esc(lbl)}</label>` +
        `<input type="${itype}"${step} class="rf-input rf-num" data-fkey="${esc(f.key)}" value="${esc(val)}">` +
        `${showSlider ? `<input type="range" class="rf-slider" data-skey="${esc(f.key)}" min="${sMin.toFixed(4)}" max="${sMax.toFixed(4)}" step="${sStep.toFixed(4)}" value="${numVal}">` : ""}` +
        `</div>`
      );
    })
    .join("");
  const commitField = (k, rawVal, type) => {
    try {
      const obj = JSON.parse($("boundJson").value || "{}");
      if (type === "checkbox") obj[k] = Boolean(rawVal);
      else if (type === "number") obj[k] = Number(rawVal);
      else obj[k] = rawVal;
      $("boundJson").value = JSON.stringify(obj, null, 2);
    } catch {
      // ignore invalid json during typing
    }
  };
  host.querySelectorAll("[data-fkey]").forEach((el) => {
    el.addEventListener("change", () => {
      const k = el.getAttribute("data-fkey");
      const val = el.type === "checkbox" ? el.checked : el.value;
      commitField(k, val, el.type);
      const sl = host.querySelector(`[data-skey="${k}"]`);
      if (sl && el.type === "number" && Number.isFinite(Number(val))) {
        sl.value = String(Number(val));
      }
      evaluateActiveBound();
    });
  });
  host.querySelectorAll("[data-skey]").forEach((sl) => {
    sl.addEventListener("input", () => {
      const k = sl.getAttribute("data-skey");
      const inp = host.querySelector(`[data-fkey="${k}"]`);
      if (inp) inp.value = sl.value;
      commitField(k, sl.value, "number");
      clearTimeout(_sliderTimer);
      _sliderTimer = setTimeout(() => evaluateActiveBound(), 140);
    });
  });
}

export function renderCascadeBuilder() {
  const box = $("cascadeBuilder");
  if (!box) return;
  const show = state.activeBoundKey === "friis_noise" || state.activeBoundKey === "iip3_sfdr_cascade";
  box.hidden = !show;
  if (!show) return;
  const rowsEl = $("cascadeRows");
  rowsEl.innerHTML = state.cascadeStages
    .map(
      (st, i) =>
        `<div class="nx-cascade-row" data-cidx="${i}">` +
        `<input class="rf-input" data-cf="name" value="${esc(st.name)}" placeholder="Stage">` +
        `<input class="rf-input rf-num" type="number" step="any" data-cf="gain_db" value="${esc(st.gain_db)}" title="Gain (dB)">` +
        `<input class="rf-input rf-num" type="number" step="any" data-cf="nf_db" value="${esc(st.nf_db)}" title="NF (dB)">` +
        `<input class="rf-input rf-num" type="number" step="any" data-cf="iip3_dbm" value="${esc(st.iip3_dbm)}" title="IIP3 (dBm)">` +
        `<button type="button" class="rf-btn rf-btn--sm rf-btn--ghost" data-cdel="${i}"${state.cascadeStages.length <= 1 ? " disabled" : ""}>×</button>` +
        `</div>`
    )
    .join("");
  rowsEl.querySelectorAll(".nx-cascade-row").forEach((row) => {
    const idx = Number(row.getAttribute("data-cidx"));
    row.querySelectorAll("[data-cf]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const fld = inp.getAttribute("data-cf");
        state.cascadeStages[idx][fld] = fld === "name" ? inp.value : Number(inp.value);
        runCascadeCompute();
      });
    });
  });
  rowsEl.querySelectorAll("[data-cdel]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-cdel"));
      state.cascadeStages.splice(idx, 1);
      renderCascadeBuilder();
      runCascadeCompute();
    });
  });
  if (state.cascadeResp) {
    const c = state.cascadeResp;
    $("cascadeSummary").innerHTML =
      `<div class="rf-metric"><span class="rf-metric__lbl">Total Gain</span><span class="rf-metric__val">${c.total_gain_db} dB</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">Total NF</span><span class="rf-metric__val rf-metric__val--ok">${c.total_nf_db} dB</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">Total IIP3</span><span class="rf-metric__val rf-metric__val--copper">${c.total_iip3_dbm} dBm</span></div>`;
    $("cascadePlotHost").innerHTML = renderCascadeWaterfallSvg(c);
  }
}

export async function runCascadeCompute() {
  try {
    state.cascadeResp = await postJson("/api/cascade", { stages: state.cascadeStages, temp_k: 290.0 });
    renderCascadeBuilder();
  } catch (err) {
    toast(err.message, "fail");
  }
}

export function renderLinkBudgetResult() {
  const data = state.budgetResp;
  const empty = $("budgetEmpty");
  const content = $("budgetContent");
  if (!empty || !content) return;
  if (!data || !data.budget) {
    empty.hidden = false;
    content.hidden = true;
    return;
  }
  const b = data.budget;
  empty.hidden = true;
  content.hidden = false;
  const fmtOpt = (v, unit) => (v == null || !Number.isFinite(Number(v)) ? "—" : `${Number(v).toFixed(2)} ${unit}`);
  $("lbGain").textContent = fmtOpt(b.total_gain_db, "dB");
  $("lbNf").textContent = fmtOpt(b.total_nf_db, "dB");
  $("lbIip3").textContent = fmtOpt(b.total_iip3_dbm, "dBm");
  $("lbSfdr").textContent = fmtOpt(b.sfdr_db, "dB");
  $("lbMds").textContent = fmtOpt(b.mds_dbm, "dBm");
  $("lbBottleneck").textContent = b.bottleneck_stage || "—";

  const cls = stCls(b.overall_status);
  const coh =
    b.coherent_iip3_dbm != null ? ` · Coherent IIP3: ${Number(b.coherent_iip3_dbm).toFixed(2)} dBm` : "";
  const enob = b.adc_enob != null ? ` · ADC ENOB: ${Number(b.adc_enob).toFixed(2)} bits` : "";
  $("budgetVerdict").innerHTML =
    `<div class="rf-verdict rf-verdict--${cls}">` +
    `<span class="rf-verdict__dot"></span><div class="rf-verdict__body">` +
    `<div class="rf-verdict__title">${esc(stTxt(b.overall_status))} · ${esc(b.name)} (exit ${b.exit_code})</div>` +
    `<div class="rf-verdict__msg">NF BN: ${esc(b.nf_bottleneck_stage || "—")} · IM3 BN: ${esc(b.linearity_bottleneck_stage || "—")}${esc(coh)}${esc(enob)}</div>` +
    `</div></div>`;

  const wfData = {
    stages: (b.stages || []).map((st) => ({
      name: st.name,
      cum_gain_db: st.cum_gain_db ?? 0,
      cum_nf_db: st.cum_nf_db ?? 0,
      cum_iip3_dbm: st.cum_iip3_dbm ?? 0,
    })),
  };
  $("budgetPlotHost").innerHTML = renderCascadeWaterfallSvg(wfData);

  const fmtPct = (v) => (v == null || !Number.isFinite(Number(v)) ? "—" : `${(Number(v) * 100).toFixed(1)}%`);
  const rowsHtml = (b.stages || [])
    .map((st) => {
      const isBn = st.name === b.bottleneck_stage;
      const bnBadge = isBn ? ` <span class="rf-badge rf-badge--err">BN</span>` : "";
      return (
        `<tr>` +
        `<td><b>${esc(st.name)}</b>${bnBadge}</td>` +
        `<td><code>${esc(st.kind)}</code></td>` +
        `<td class="rf-td--num">${fmtNum(st.gain_db)}</td>` +
        `<td class="rf-td--num">${fmtNum(st.nf_db)}</td>` +
        `<td class="rf-td--num">${fmtNum(st.iip3_dbm)}</td>` +
        `<td class="rf-td--num">${fmtNum(st.cum_gain_db)}</td>` +
        `<td class="rf-td--num">${fmtNum(st.cum_nf_db)}</td>` +
        `<td class="rf-td--num">${fmtNum(st.cum_iip3_dbm)}</td>` +
        `<td class="rf-td--num">${fmtPct(st.noise_contrib_frac)}</td>` +
        `<td class="rf-td--num">${fmtPct(st.distortion_contrib_frac)}</td>` +
        `<td class="rf-td--num">${fmtNum(st.d_nf_sys_db_per_db_nf)}</td>` +
        `<td class="rf-td--num">${fmtNum(st.d_iip3_sys_db_per_db_iip3)}</td>` +
        `<td class="rf-td--num">${fmtNum(st.d_iip3_sys_db_per_db_gain)}</td>` +
        `</tr>`
      );
    })
    .join("");
  $("budgetTableWrap").innerHTML =
    `<table class="rf-table"><thead><tr>` +
    `<th>Stage</th><th>Kind</th>` +
    `<th class="rf-td--num">Gain (dB)</th><th class="rf-td--num">NF (dB)</th><th class="rf-td--num">IIP3 (dBm)</th>` +
    `<th class="rf-td--num">Cum G</th><th class="rf-td--num">Cum NF</th><th class="rf-td--num">Cum IIP3</th>` +
    `<th class="rf-td--num">${esc(t("budget_th_nc"))}</th><th class="rf-td--num">${esc(t("budget_th_dc"))}</th>` +
    `<th class="rf-td--num" title="${esc(t("tip_elasticity"))}">${esc(t("budget_th_dnf"))}</th>` +
    `<th class="rf-td--num" title="${esc(t("tip_elasticity"))}">${esc(t("budget_th_dip3"))}</th>` +
    `<th class="rf-td--num" title="${esc(t("tip_elasticity"))}">${esc(t("budget_th_dg"))}</th>` +
    `</tr></thead><tbody>${rowsHtml}</tbody></table>`;
}

function _inferStageKind(name) {
  const n = String(name || "").toLowerCase();
  if (n.includes("ant")) return "antenna";
  if (n.includes("bpf") || n.includes("lpf") || n.includes("filter")) return "filter";
  if (n.includes("mix")) return "mixer";
  if (n.includes("att") || n.includes("pad")) return "attenuator";
  if (n.includes("adc")) return "adc";
  if (n.includes("pa")) return "pa";
  return "lna";
}

export async function runLinkBudgetDemo(useDemo = true) {
  try {
    const payload = useDemo
      ? { demo: true }
      : {
          name: "Custom Cascade Budget",
          bandwidth: "20 MHz",
          temp_k: 290.0,
          stages: state.cascadeStages.map((s) => ({
            name: s.name,
            kind: _inferStageKind(s.name),
            gain_db: Number(s.gain_db),
            nf_db: Number(s.nf_db),
            iip3_dbm: Number(s.iip3_dbm),
          })),
        };
    state.budgetResp = await postJson("/api/budget", payload);
    renderLinkBudgetResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}

export function renderBoundResult() {
  const rep = state.boundResp;
  const r = rep && rep.results && rep.results[0];
  if (!r) return;
  const cls = stCls(r.status);
  $("boundVerdict").innerHTML =
    `<div class="rf-verdict rf-verdict--${cls}">` +
    `<span class="rf-verdict__dot"></span><div class="rf-verdict__body">` +
    `<div class="rf-verdict__title">${esc(stTxt(r.status))} · ${esc(r.rule_id)}</div>` +
    `<div class="rf-verdict__msg">${esc(r.message || "")}</div>` +
    `</div></div>`;
  const assump = r.assumptions_checked || [];
  $("boundAssumptions").innerHTML = assump.length
    ? `<span class="rf-card__sub">${esc(t("bounds_assumptions"))}:</span> ` +
      assump.map((a) => `<span class="nx-assump-pill">${esc(a)}</span>`).join(" ")
    : "";
  $("bkMeas").textContent = `${fmtNum(r.measured)}${r.units ? ` ${r.units}` : ""}`;
  $("bkLim").textContent = `${fmtNum(r.limit)}${r.units ? ` ${r.units}` : ""}`;
  $("bkMgn").textContent = `${fmtNum(r.margin)}${r.units ? ` ${r.units}` : ""}`;

  const pHost = $("paretoHost");
  const pNote = $("paretoNote");
  const curve = state.paretoResp && state.paretoResp.curve;
  if (curve) {
    pHost.hidden = false;
    pHost.innerHTML = renderParetoSvg(curve, 760, 248, r.status);
    pNote.textContent = curve.annotation || "";
  } else {
    pHost.hidden = true;
    pNote.textContent = t("pareto_empty");
  }
}

export async function evaluateActiveBound() {
  if (!state.catalog) return;
  const b = state.catalog.bounds.find((x) => x.short_key === state.activeBoundKey);
  if (!b) return;
  let cfg = {};
  try {
    cfg = JSON.parse($("boundJson").value || "{}");
  } catch {
    toast(t("toast_bad_json"), "fail");
    return;
  }
  try {
    const [bRes, pRes] = await Promise.all([
      postJson("/api/bounds", { rule_key: b.short_key, device: b.preset_device, config: cfg }),
      b.has_pareto
        ? postJson("/api/pareto", { rule_key: b.short_key, config: cfg })
        : Promise.resolve({ curve: null }),
    ]);
    state.boundResp = bRes.report;
    state.paretoResp = pRes;
    renderBoundResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}

export async function selectBound(key) {
  if (!state.catalog) return;
  const b = state.catalog.bounds.find((x) => x.short_key === key);
  if (!b) return;
  state.activeBoundKey = key;
  $("boundActiveTitle").textContent = `${_ruleName(b)}${b.has_pareto ? " ★" : ""}`;
  $("boundProvenance").textContent = b.provenance || "";
  $("boundJson").value = JSON.stringify(b.preset_config || {}, null, 2);
  renderBoundList();
  renderBoundForm(key, b.preset_config || {});
  renderCascadeBuilder();
  await evaluateActiveBound();
  if (key === "friis_noise" || key === "iip3_sfdr_cascade") {
    await runCascadeCompute();
  }
}

/* ── Loop Bench v4.0: Certified Feasibility Polytope & Chebyshev Ball ── */
function _renderPolytopeSliceSvg(sl, priors) {
  if (!sl) return "";
  const w = 680;
  const h = 300;
  const pl = 56;
  const pr = 24;
  const pt = 28;
  const pb = 42;
  const pw = w - pl - pr;
  const ph = h - pt - pb;
  const xr = sl.x_range || [0, 1];
  const yr = sl.y_range || [0, 1];
  const x0 = Number(xr[0]);
  const x1 = Number(xr[1]);
  const y0 = Number(yr[0]);
  const y1 = Number(yr[1]);
  const dx = Math.max(x1 - x0, 1e-9);
  const dy = Math.max(y1 - y0, 1e-9);
  const sx = (v) => pl + ((Number(v) - x0) / dx) * pw;
  const sy = (v) => pt + ph - ((Number(v) - y0) / dy) * ph;

  const gridLines = [];
  for (let i = 0; i <= 4; i++) {
    const gx = pl + (pw * i) / 4;
    const gy = pt + (ph * i) / 4;
    const xv = x0 + (dx * i) / 4;
    const yv = y1 - (dy * i) / 4;
    gridLines.push(
      `<line x1="${gx.toFixed(1)}" y1="${pt}" x2="${gx.toFixed(1)}" y2="${pt + ph}" stroke="var(--grid-minor)" stroke-width="1"/>` +
        `<text x="${gx.toFixed(1)}" y="${pt + ph + 16}" text-anchor="middle" fill="var(--t3)" font-size="11">${xv.toFixed(3)}</text>` +
        `<line x1="${pl}" y1="${gy.toFixed(1)}" x2="${pl + pw}" y2="${gy.toFixed(1)}" stroke="var(--grid-minor)" stroke-width="1"/>` +
        `<text x="${pl - 8}" y="${(gy + 4).toFixed(1)}" text-anchor="end" fill="var(--t3)" font-size="11">${yv.toFixed(2)}</text>`
    );
  }

  const verts = Array.isArray(sl.vertices) ? sl.vertices : [];
  const polyEl =
    verts.length >= 3
      ? `<polygon points="${verts.map(([vx, vy]) => `${sx(vx).toFixed(1)},${sy(vy).toFixed(1)}`).join(" ")}" fill="var(--int-soft)" stroke="var(--int)" stroke-width="2"/>`
      : "";

  const [cxV, cyV] = sl.center || [0.5 * (x0 + x1), 0.5 * (y0 + y1)];
  const [rxV, ryV] = sl.radii || [0, 0];
  const rxPx = Math.max(2, (Number(rxV) / dx) * pw);
  const ryPx = Math.max(2, (Number(ryV) / dy) * ph);
  const ballEl =
    `<ellipse cx="${sx(cxV).toFixed(1)}" cy="${sy(cyV).toFixed(1)}" rx="${rxPx.toFixed(1)}" ry="${ryPx.toFixed(1)}" fill="var(--copper-dim)" stroke="var(--copper)" stroke-width="1.8" stroke-dasharray="5 3"/>` +
    `<circle cx="${sx(cxV).toFixed(1)}" cy="${sy(cyV).toFixed(1)}" r="4.5" fill="var(--copper)"/>`;

  const pkMap = { fbw: "bw_frac", rl_db: "rl_db", il_db: "il_db", ka: "ka" };
  const pxKey = pkMap[sl.x_var] || sl.x_var;
  const pyKey = pkMap[sl.y_var] || sl.y_var;
  const priorEls = (priors || [])
    .map((p) => {
      const px = p[pxKey];
      const py = p[pyKey];
      if (px == null || py == null) return "";
      if (Number(px) < x0 || Number(px) > x1 || Number(py) < y0 || Number(py) > y1) return "";
      const cxP = sx(px).toFixed(1);
      const cyP = sy(py).toFixed(1);
      return (
        `<circle cx="${cxP}" cy="${cyP}" r="5" fill="var(--ok)" stroke="var(--surface)" stroke-width="1.2">` +
        `<title>${esc(p.label || "prior")}: (${Number(px).toFixed(3)}, ${Number(py).toFixed(3)})</title></circle>` +
        `<text x="${(Number(cxP) + 7).toFixed(1)}" y="${(Number(cyP) + 4).toFixed(1)}" fill="var(--t1)" font-size="10.5">${esc(p.label || "prior")}</text>`
      );
    })
    .join("");

  return (
    `<svg viewBox="0 0 ${w} ${h}" width="100%" style="display:block;max-height:320px">` +
    `<rect x="${pl}" y="${pt}" width="${pw}" height="${ph}" fill="var(--canvas)" stroke="var(--grid-major)" stroke-width="1"/>` +
    gridLines.join("") +
    polyEl +
    ballEl +
    priorEls +
    `<text x="${pl + pw / 2}" y="${h - 8}" text-anchor="middle" fill="var(--t1)" font-size="12" font-weight="600">${esc(sl.x_label || sl.x_var)}</text>` +
    `<text x="16" y="${pt + ph / 2}" text-anchor="middle" transform="rotate(-90 16 ${pt + ph / 2})" fill="var(--t1)" font-size="12" font-weight="600">${esc(sl.y_label || sl.y_var)}</text>` +
    `<text x="${pl + 6}" y="17" fill="var(--t2)" font-size="11.5" font-weight="600">${esc(sl.x_label || sl.x_var)} vs ${esc(sl.y_label || sl.y_var)} · center=(${Number(cxV).toFixed(3)}, ${Number(cyV).toFixed(3)})</text>` +
    `</svg>`
  );
}

export function renderFeasibilityPolytope() {
  const data = state.feasResp;
  const empty = $("polyEmpty");
  const content = $("polyContent");
  if (!empty || !content) return;
  const poly = data && data.polytope;
  if (!poly || !poly.slices) {
    empty.hidden = false;
    content.hidden = true;
    return;
  }
  empty.hidden = true;
  content.hidden = false;
  const cb = poly.chebyshev_ball || {};
  const bv = poly.bounds_verification || {};
  if ($("pkRadius")) $("pkRadius").textContent = cb.radius_normalized != null ? Number(cb.radius_normalized).toFixed(4) : "—";
  if ($("pkHs")) $("pkHs").textContent = String(poly.halfspace_count ?? 0);
  if ($("pkBv")) $("pkBv").textContent = `${bv.bounds_evaluated ?? 0}/${bv.bounds_total ?? 40}`;
  if ($("pkFp")) $("pkFp").textContent = String(bv.false_positive_count ?? 0);

  const ok = Boolean(poly.feasible) && Number(bv.false_positive_count ?? 0) === 0;
  const ctr = cb.center || {};
  $("polyVerdict").innerHTML =
    `<div class="rf-verdict rf-verdict--${ok ? "ok" : "err"}">` +
    `<span class="rf-verdict__dot"></span><div class="rf-verdict__body">` +
    `<div class="rf-verdict__title">${ok ? (state.lang === "zh" ? "认证可行（零误报）" : "CERTIFIED FEASIBLE (0 FP)") : (state.lang === "zh" ? "当前约束空集" : "INFEASIBLE")} · derived=true · not_a_solver_result=true</div>` +
    `<div class="rf-verdict__msg">Center: FBW=${fmtNum(ctr.fbw)} · RL=${fmtNum(ctr.rl_db)} dB · IL=${fmtNum(ctr.il_db)} dB · ka=${fmtNum(ctr.ka)} · Cohn=${esc(bv.cohn_scope || "—")}</div>` +
    `</div></div>`;

  const sl = poly.slices[state.feasSlice] || poly.slices.fbw_vs_rl;
  $("polyPlotHost").innerHTML = _renderPolytopeSliceSvg(sl, poly.prior_points || data.prior_points || []);
}

export async function runFeasibilityDemo(useDemo = true) {
  try {
    const fGhz = useDemo ? 3.5 : Number($("polyFghz")?.value || 3.5);
    const bwFrac = useDemo ? 0.06 : Number($("polyFbw")?.value || 0.06);
    const erRaw = useDemo ? "3.55" : ($("polyEr")?.value || "").trim();
    const lbRaw = useDemo ? "2.0" : ($("polyLoss")?.value || "").trim();
    if (useDemo) {
      if ($("polyFghz")) $("polyFghz").value = "3.5";
      if ($("polyFbw")) $("polyFbw").value = "0.06";
      if ($("polyEr")) $("polyEr").value = "3.55";
      if ($("polyLoss")) $("polyLoss").value = "2.0";
    }
    const payload = {
      f_ghz: fGhz,
      bw_frac: bwFrac,
      ...(erRaw ? { er: Number(erRaw) } : {}),
      ...(lbRaw ? { loss_budget_db: Number(lbRaw) } : {}),
      demo: true,
    };
    state.feasResp = await postJson("/api/feasibility", payload);
    renderFeasibilityPolytope();
  } catch (err) {
    toast(err.message, "fail");
  }
}
