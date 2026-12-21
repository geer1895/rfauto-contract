/* rfauto · Contract v2.0.0 — Home Launchpad & Inline Split-Scale Demo Preview */

import { $, esc, state, t } from "./state.js";
import { renderSplotSvg } from "./viz.js";

function _formatDemoMetrics(item) {
  const m = item.metrics || {};
  const list = [];
  if (m.min_s11_db != null) list.push({ lbl: t("demo_m_min_s11"), val: `${m.min_s11_db.toFixed(1)}` });
  if (m.min_s11_ghz != null) list.push({ lbl: t("demo_m_f_dip"), val: `${m.min_s11_ghz.toFixed(2)}` });
  if (m.max_s21_db != null) list.push({ lbl: t("demo_m_max_s21"), val: `${m.max_s21_db.toFixed(1)}` });
  else if (m.nfmin_min_db != null) list.push({ lbl: t("demo_m_nfmin"), val: `${m.nfmin_min_db.toFixed(2)}` });
  list.push({ lbl: t("demo_m_shape"), val: `${item.n_ports}P / ${item.n_freqs}` });
  return list;
}

export function renderDemoPreview(loadInspectSample) {
  const host = $("homeDemoPreview");
  if (!host) return;
  const item = state.activeDemoIdx != null ? state.showcase[state.activeDemoIdx] : null;
  if (!item) {
    host.hidden = true;
    host.innerHTML = "";
    return;
  }
  host.hidden = false;
  const traces = [];
  if (Array.isArray(item.s11_db) && item.s11_db.length) {
    traces.push({ name: "S11", color: "var(--s11)", y: item.s11_db });
  }
  if (Array.isArray(item.s22_db) && item.s22_db.length) {
    traces.push({ name: "S22", color: "var(--s22)", y: item.s22_db });
  }
  if (Array.isArray(item.s21_db) && item.s21_db.length) {
    traces.push({ name: "S21", color: "var(--s21)", y: item.s21_db });
  }
  if (Array.isArray(item.s12_db) && item.s12_db.length) {
    traces.push({ name: "S12", color: "var(--s12)", y: item.s12_db });
  }
  const svg = renderSplotSvg({
    freqGhz: item.freq_ghz || [],
    traces,
    yLabel: "dB",
    splitPanes: true,
    width: 820,
    height: 280,
  });
  const mHtml = _formatDemoMetrics(item)
    .map(
      (m) =>
        `<div class="rf-kpi-cell"><span class="rf-kpi-cell__lbl">${esc(m.lbl)}</span>` +
        `<span class="rf-kpi-cell__val">${esc(m.val)}</span></div>`
    )
    .join("");
  host.innerHTML =
    `<div class="nx-demo-preview__head">` +
    `<div class="nx-demo-preview__meta"><strong>${esc(t(item.title_key))}</strong>` +
    `<span class="rf-num">${esc(item.filename)} · ${item.f_min_ghz}–${item.f_max_ghz} GHz</span></div>` +
    `<div class="nx-row">` +
    `<button type="button" class="rf-btn rf-btn--sm rf-btn--primary" id="demoOpenFullBtn">${esc(t("demo_btn_open_inspect"))}</button>` +
    `<button type="button" class="rf-btn rf-btn--sm" id="demoCollapseBtn">${esc(t("demo_btn_collapse"))}</button>` +
    `</div></div>` +
    `<div class="nx-demo-preview__grid">` +
    `<div class="rf-plot-host">${svg}</div>` +
    `<div class="nx-stack" style="gap:8px">${mHtml}` +
    `<p class="rf-card__sub" style="margin:6px 0 0;line-height:1.5">${esc(t(item.desc_key))}</p></div>` +
    `</div>`;
  const btn = $("demoOpenFullBtn");
  if (btn) btn.addEventListener("click", () => loadInspectSample(item.filename, item.origin));
  const cBtn = $("demoCollapseBtn");
  if (cBtn) {
    cBtn.addEventListener("click", () => {
      state.activeDemoIdx = null;
      renderShowcase(loadInspectSample);
    });
  }
}

export function renderShowcase(loadInspectSample) {
  const host = $("homeShowcase");
  if (!host) return;
  if (!state.showcase.length) {
    host.innerHTML = "";
    return;
  }
  host.innerHTML = state.showcase
    .map((item, idx) => {
      const isAct = idx === state.activeDemoIdx;
      const metrics = _formatDemoMetrics(item).slice(0, 3);
      return (
        `<article class="nx-demo-card${isAct ? " nx-demo-card--on" : ""}" data-demo-idx="${idx}">` +
        `<div class="nx-demo-card__head">` +
        `<h3 class="nx-demo-card__title">${esc(t(item.title_key))}</h3>` +
        `<span class="rf-badge rf-badge--muted">${item.n_ports}P</span>` +
        `</div>` +
        `<p class="nx-demo-card__sum">${esc(t(item.desc_key))}</p>` +
        `<div class="nx-demo-card__metrics">${metrics
          .map((m) => `<div class="nx-demo-kv"><span>${esc(m.lbl)}</span><b>${esc(m.val)}</b></div>`)
          .join("")}</div>` +
        `<div class="nx-demo-card__actions">` +
        `<button type="button" class="rf-btn rf-btn--sm${isAct ? " rf-btn--primary" : ""}" data-demo-preview="${idx}">` +
        `${esc(isAct ? t("demo_btn_active") : t("demo_btn_preview"))}</button>` +
        `<button type="button" class="rf-btn rf-btn--sm rf-btn--ghost" data-demo-inspect="${idx}">${esc(t("demo_btn_open_inspect"))}</button>` +
        `</div></article>`
      );
    })
    .join("");
  host.querySelectorAll("[data-demo-idx]").forEach((card) => {
    card.addEventListener("click", (e) => {
      const openBtn = e.target.closest("[data-demo-inspect]");
      const idx = Number(card.getAttribute("data-demo-idx"));
      if (openBtn) {
        const it = state.showcase[idx];
        if (it) loadInspectSample(it.filename, it.origin);
        return;
      }
      state.activeDemoIdx = idx;
      renderShowcase(loadInspectSample);
      renderDemoPreview(loadInspectSample);
    });
  });
  renderDemoPreview(loadInspectSample);
}

export function updateHomeKpis() {
  if ($("kpiHomeSamples")) $("kpiHomeSamples").textContent = Number(state.dsTotalAvailable || 0).toLocaleString();
  if ($("kpiHomeBounds") && state.catalog) $("kpiHomeBounds").textContent = String(state.catalog.bounds_count);
  if ($("kpiHomeMetrics") && state.catalog) $("kpiHomeMetrics").textContent = String(state.catalog.pareto_count ?? 27);
}
