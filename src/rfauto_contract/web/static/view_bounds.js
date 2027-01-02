/* rfauto · Contract v1.10.0 — 41 RF-Bounds Studio, 27 Pareto Curves & Interactive Cascade Builder */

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

/* ── 4-Axis Independent Pre-Flight Feasibility & Relaxation ── */
function _statusColorVar(status) {
  if (status === "PASS") return "var(--pass)";
  if (status === "FAIL") return "var(--fail)";
  if (status === "WARN") return "var(--partial)";
  return "var(--t3)";
}

function _renderFeasibilityAxesSvg(axes) {
  const entries = [
    ["bode_fano", state.lang === "zh" ? "Bode-Fano 匹配" : "Bode-Fano Match"],
    ["chu_harrington", state.lang === "zh" ? "Chu-Harrington 尺寸" : "Chu-Harrington Size"],
    ["cohn_loss", state.lang === "zh" ? "Cohn 滤波插损" : "Cohn Filter Loss"],
    ["friis_noise", state.lang === "zh" ? "Friis 噪声底" : "Friis Noise Floor"],
  ];
  const w = 680;
  const h = 210;
  const pl = 172;
  const pr = 110;
  const pt = 22;
  const rowH = 42;
  const bw = w - pl - pr;
  const rows = entries
    .map(([key, label], i) => {
      const ax = axes[key] || {};
      const st = String(ax.status || "OUT_OF_SCOPE");
      const score = Math.max(0, Math.min(1, Number(ax.score ?? 0)));
      const y = pt + i * rowH;
      const barW = Math.max(2, score * bw);
      const col = _statusColorVar(st);
      return (
        `<text x="${pl - 12}" y="${y + 20}" text-anchor="end" fill="var(--t1)" font-size="12" font-weight="600">${esc(label)}</text>` +
        `<rect x="${pl}" y="${y + 7}" width="${bw}" height="18" rx="4" fill="var(--canvas)" stroke="var(--grid-major)" stroke-width="1"/>` +
        `<rect x="${pl}" y="${y + 7}" width="${barW.toFixed(1)}" height="18" rx="4" fill="${col}" opacity="0.88"/>` +
        `<text x="${pl + bw + 10}" y="${y + 20}" fill="${col}" font-size="11.5" font-weight="700">${esc(st)} · ${score.toFixed(2)}</text>`
      );
    })
    .join("");
  return (
    `<svg viewBox="0 0 ${w} ${h}" width="100%" style="display:block;max-height:220px">` +
    rows +
    `</svg>`
  );
}

export function renderFeasibilityAxes() {
  const data = state.feasResp;
  const empty = $("feasEmpty");
  const content = $("feasContent");
  if (!empty || !content) return;
  const axes = data && data.axes;
  if (!axes || typeof axes !== "object") {
    empty.hidden = false;
    content.hidden = true;
    return;
  }
  empty.hidden = true;
  content.hidden = false;

  const bf = axes.bode_fano || {};
  const chu = axes.chu_harrington || {};
  const cohn = axes.cohn_loss || {};
  const friis = axes.friis_noise || {};
  const ok = Boolean(data.feasible);

  if ($("fkStatus")) {
    $("fkStatus").textContent = ok ? (state.lang === "zh" ? "可行" : "FEASIBLE") : (state.lang === "zh" ? "需放宽" : "RELAX");
    $("fkStatus").className = `rf-metric__val ${ok ? "rf-metric__val--ok" : "rf-metric__val--err"}`;
  }
  if ($("fkBf")) $("fkBf").textContent = bf.rl_ceiling_db != null ? `${fmtNum(bf.rl_ceiling_db)} dB` : "—";
  if ($("fkChu")) $("fkChu").textContent = chu.min_ka_required != null ? fmtNum(chu.min_ka_required) : "—";
  if ($("fkCohn")) {
    $("fkCohn").textContent = cohn.il_order3_db != null ? `${fmtNum(cohn.il_order3_db)} dB` : String(cohn.status || "—");
  }

  $("feasVerdict").innerHTML =
    `<div class="rf-verdict rf-verdict--${ok ? "ok" : "err"}">` +
    `<span class="rf-verdict__dot"></span><div class="rf-verdict__body">` +
    `<div class="rf-verdict__title">${ok ? (state.lang === "zh" ? "四轴单极限预审通过" : "4-AXIS CHECK PASSED") : (state.lang === "zh" ? "存在超出物理极限的约束" : "CONSTRAINT EXCEEDS BOUND")} · mode=${esc(data.mode || "per_rule_single_bound")} · derived=true</div>` +
    `<div class="rf-verdict__msg">Bode-Fano RL=${fmtNum(bf.rl_ceiling_db)} dB · Chu min(ka)=${fmtNum(chu.min_ka_required)} · Cohn=${esc(cohn.status || "—")} · Friis NF=${fmtNum(friis.system_nf_floor_db)} dB</div>` +
    `</div></div>`;

  $("feasPlotHost").innerHTML = _renderFeasibilityAxesSvg(axes);

  const rels = Array.isArray(data.minimal_relaxations) ? data.minimal_relaxations : [];
  if ($("feasRelaxHost")) {
    if (rels.length === 0) {
      $("feasRelaxHost").innerHTML =
        `<div class="rf-empty--inline">${state.lang === "zh" ? "当前输入无需放宽约束。" : "No parameter relaxations needed for current inputs."}</div>`;
    } else {
      $("feasRelaxHost").innerHTML =
        `<div class="rf-table-wrap"><table class="rf-table"><thead><tr><th>${state.lang === "zh" ? "类型" : "Kind"}</th><th>${state.lang === "zh" ? "最小放宽建议" : "Minimal Relaxation Hint"}</th></tr></thead><tbody>` +
        rels
          .map((r) => `<tr><td><code>${esc(r.kind || "single")}</code></td><td>${esc(r.summary || "")}</td></tr>`)
          .join("") +
        `</tbody></table></div>`;
    }
  }

  const priors = Array.isArray(data.prior_points) ? data.prior_points : [];
  if ($("feasPriorHost")) {
    if (priors.length === 0) {
      $("feasPriorHost").innerHTML = "";
    } else {
      $("feasPriorHost").innerHTML =
        `<table class="rf-table"><thead><tr><th>Prior</th><th>f0 (GHz)</th><th>FBW</th><th>IL (dB)</th><th>RL (dB)</th><th>ka</th></tr></thead><tbody>` +
        priors
          .map(
            (p) =>
              `<tr><td><code>${esc(p.label || "prior")}</code></td>` +
              `<td class="rf-num">${p.f_ghz != null ? fmtNum(p.f_ghz) : "—"}</td>` +
              `<td class="rf-num">${p.bw_frac != null ? fmtNum(p.bw_frac) : "—"}</td>` +
              `<td class="rf-num">${p.il_db != null ? fmtNum(p.il_db) : "—"}</td>` +
              `<td class="rf-num">${p.rl_db != null ? fmtNum(p.rl_db) : "—"}</td>` +
              `<td class="rf-num">${p.ka != null ? fmtNum(p.ka) : "—"}</td></tr>`
          )
          .join("") +
        `</tbody></table>`;
    }
  }
}

export async function runFeasibilityDemo(useDemo = true) {
  try {
    const fGhz = useDemo ? 3.5 : Number($("feasFghz")?.value || 3.5);
    const bwFrac = useDemo ? 0.06 : Number($("feasFbw")?.value || 0.06);
    const erRaw = useDemo ? "3.55" : ($("feasEr")?.value || "").trim();
    const lbRaw = useDemo ? "2.0" : ($("feasLoss")?.value || "").trim();
    if (useDemo) {
      if ($("feasFghz")) $("feasFghz").value = "3.5";
      if ($("feasFbw")) $("feasFbw").value = "0.06";
      if ($("feasEr")) $("feasEr").value = "3.55";
      if ($("feasLoss")) $("feasLoss").value = "2.0";
    }
    const payload = {
      f_ghz: fGhz,
      bw_frac: bwFrac,
      ...(erRaw ? { er: Number(erRaw) } : {}),
      ...(lbRaw ? { loss_budget_db: Number(lbRaw) } : {}),
      demo: true,
    };
    state.feasResp = await postJson("/api/feasibility", payload);
    renderFeasibilityAxes();
  } catch (err) {
    toast(err.message, "fail");
  }
}
