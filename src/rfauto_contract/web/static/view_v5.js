/* Loop Bench v5.x Suite View: SI/PI Waterfall, Multiphysics Slice, PDN, X-Param, Fleet, Formal & RFPack v3 */

import { postJson } from "./api.js";
import { $, esc, state, t, toast } from "./state.js";
import { renderMultiphysicsSliceSvg, renderPulseWaterfallSvg } from "./viz.js";

function badgeClass(status, exitCode) {
  const st = String(status || "").toUpperCase();
  if (exitCode === 2 || st === "HARD_VIOLATION") return "err";
  if (st === "PASS") return "ok";
  if (st === "FAIL" || st === "ERROR") return "err";
  if (st === "WARN") return "warn";
  if (st === "OUT_OF_SCOPE") return "oos";
  return "muted";
}

function renderJsonBox(hostId, data) {
  const el = $(hostId);
  if (!el) return;
  const ec = data.exit_code !== undefined ? Number(data.exit_code) : undefined;
  const st = String(data.overall_status || data.status || (data.feasible === false ? "FAIL" : "PASS")).toUpperCase();
  const cls = badgeClass(st, ec);
  const exitTag = ec !== undefined ? ` · exit=${esc(String(ec))}` : "";
  el.innerHTML =
    `<div class="nx-row" style="gap:8px;margin-bottom:8px">` +
    `<span class="rf-badge rf-badge--${cls}">${esc(st)}${exitTag}</span>` +
    `<span class="rf-num" style="font-size:12px;color:var(--t2);overflow-wrap:anywhere">${esc(data.message || "")}</span>` +
    `</div>` +
    `<details open><summary class="rf-card__sub" style="cursor:pointer;margin-bottom:6px">${esc(t("raw_json"))}</summary>` +
    `<pre class="rf-code-pre">${esc(JSON.stringify(data, null, 2))}</pre></details>`;
}

export function renderV5Sipi() {
  const data = state.v5SipiResp;
  if (!data) return;
  const wf = data.pulse_response_waterfall;
  const kpiHost = $("v5SipiKpis");
  const wfHost = $("v5SipiWaterfallHost");
  if (kpiHost && wf) {
    const ffe = Array.isArray(wf.optimal_ffe_taps) ? wf.optimal_ffe_taps.join(", ") : "—";
    kpiHost.hidden = false;
    kpiHost.innerHTML =
      `<div class="rf-metric"><span class="rf-metric__lbl">COM (No EQ)</span><span class="rf-metric__val rf-metric__val--sm">${esc(Number(wf.com_no_eq_db).toFixed(2))} dB</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">COM (Opt EQ)</span><span class="rf-metric__val rf-metric__val--sm rf-metric__val--ok">${esc(Number(wf.com_opt_db).toFixed(2))} dB</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">EQ Gain</span><span class="rf-metric__val rf-metric__val--sm rf-metric__val--copper">${Number(wf.eq_gain_com_db) >= 0 ? "+" : ""}${esc(Number(wf.eq_gain_com_db).toFixed(2))} dB</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">CTLE / FFE</span><span class="rf-metric__val" style="font-size:12px">${esc(String(wf.optimal_ctle_db))} dB · [${esc(ffe)}]</span></div>`;
  }
  if (wfHost && wf) {
    wfHost.hidden = false;
    wfHost.innerHTML = renderPulseWaterfallSvg(wf);
  }
  renderJsonBox("v5SipiOut", data);
}

export function renderV5Multiphysics() {
  const data = state.v5MpResp;
  if (!data) return;
  const field = state.v5MpField || data.field || "temperature_c";
  const kpiHost = $("v5MpKpis");
  const svgHost = $("v5MpSliceHost");
  if (kpiHost) {
    kpiHost.hidden = false;
    kpiHost.innerHTML =
      `<div class="rf-metric"><span class="rf-metric__lbl">T max</span><span class="rf-metric__val rf-metric__val--sm">${data.temperature_c != null ? esc(Number(data.temperature_c).toFixed(1)) + " °C" : "—"}</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">von Mises</span><span class="rf-metric__val rf-metric__val--sm">${data.von_mises_mpa != null ? esc(Number(data.von_mises_mpa).toFixed(1)) + " MPa" : "—"}</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">Ruze Loss</span><span class="rf-metric__val rf-metric__val--sm rf-metric__val--copper">${data.ruze_loss_db != null ? esc(Number(data.ruze_loss_db).toFixed(4)) + " dB" : "—"}</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">Multipactor</span><span class="rf-metric__val rf-metric__val--sm ${Number(data.multipactor_margin_db) < 0 ? "rf-metric__val--err" : "rf-metric__val--ok"}">${data.multipactor_margin_db != null ? esc(Number(data.multipactor_margin_db).toFixed(2)) + " dB" : "—"}</span></div>`;
  }
  if (svgHost) {
    svgHost.hidden = false;
    svgHost.innerHTML = renderMultiphysicsSliceSvg(data, { field });
  }
  renderJsonBox("v5MpOut", data);
}

export function renderV5RfpackV3() {
  const data = state.v5RpV3Resp;
  if (!data) return;
  const kpiHost = $("v5RpV3Kpis");
  const keysHost = $("v5RpV3Keys");
  const detailHost = $("v5RpV3Detail");
  const ec = Number(data.overall_exit_code ?? data.exit_code ?? 0);
  if (kpiHost) {
    kpiHost.hidden = false;
    kpiHost.innerHTML =
      `<div class="rf-metric"><span class="rf-metric__lbl">${esc(t("v5_rpv3_kpi_keys"))}</span><span class="rf-metric__val rf-metric__val--sm rf-metric__val--copper">${esc(String(data.keys_present_count))}/${esc(String(data.keys_total_count))}</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">SHA-256</span><span class="rf-metric__val rf-metric__val--sm ${data.sha256_verified ? "rf-metric__val--ok" : "rf-metric__val--err"}">${data.sha256_verified ? "OK" : "FAIL"}</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">${esc(t("v5_rpv3_kpi_status"))}</span><span class="rf-metric__val rf-metric__val--sm ${ec === 0 ? "rf-metric__val--ok" : "rf-metric__val--err"}">${esc(String(data.overall_status))}</span></div>` +
      `<div class="rf-metric"><span class="rf-metric__lbl">Exit Code</span><span class="rf-metric__val rf-metric__val--sm ${ec === 0 ? "rf-metric__val--ok" : "rf-metric__val--err"}">${esc(String(ec))}</span></div>`;
  }
  const rows = Array.isArray(data.keys) ? data.keys : [];
  if (!state.v5RpV3ActiveKey && rows.length) state.v5RpV3ActiveKey = rows[0].key;
  if (keysHost) {
    keysHost.hidden = false;
    keysHost.innerHTML = rows
      .map((r) => {
        const cls = badgeClass(r.status, r.exit_code);
        const shaShort = r.sha256 ? `${String(r.sha256).slice(0, 12)}…` : "—";
        const active = r.key === state.v5RpV3ActiveKey;
        return (
          `<button type="button" class="v5-key-card" data-rpv3-key="${esc(r.key)}" aria-pressed="${String(active)}">` +
          `<div class="v5-key-card__head">` +
          `<span class="v5-key-card__name">${esc(r.key)}</span>` +
          `<span class="rf-badge rf-badge--${cls}">${esc(r.status)}</span>` +
          `</div>` +
          `<span class="v5-key-card__sha">sha256: ${esc(shaShort)}</span>` +
          `</button>`
        );
      })
      .join("");
    keysHost.querySelectorAll("[data-rpv3-key]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.v5RpV3ActiveKey = btn.getAttribute("data-rpv3-key");
        renderV5RfpackV3();
      });
    });
  }
  if (detailHost) {
    const sel = rows.find((r) => r.key === state.v5RpV3ActiveKey) || rows[0];
    if (sel) {
      detailHost.hidden = false;
      detailHost.innerHTML =
        `<div class="nx-row" style="gap:8px;margin-bottom:6px">` +
        `<b class="rf-num" style="font-size:12px">${esc(sel.key)}</b>` +
        `<span class="rf-badge rf-badge--${badgeClass(sel.status, sel.exit_code)}">${esc(sel.status)}</span>` +
        `<span class="rf-card__sub" style="overflow-wrap:anywhere">${esc(sel.message || "")}</span>` +
        `</div>` +
        `<pre class="rf-code-pre">${esc(JSON.stringify(sel, null, 2))}</pre>`;
    }
  }
  renderJsonBox("v5RpV3Out", data);
}

export function switchV5Tab(tabId) {
  const tabs = ["sipi", "multiphysics", "rfpackv3", "pdn", "xparam", "fleet", "formal"];
  tabs.forEach((k) => {
    const p = $(`v5Panel-${k}`);
    if (p) p.hidden = k !== tabId;
  });
  document.querySelectorAll("#v5Tabs [data-v5tab]").forEach((b) => {
    b.setAttribute("aria-selected", String(b.getAttribute("data-v5tab") === tabId));
  });
}

async function handleRfpackV3Upload(file) {
  if (!file) return;
  try {
    const buf = await file.arrayBuffer();
    const resp = await fetch("/api/rfpack-v3-inspect", {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: buf,
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    state.v5RpV3Resp = data;
    state.v5RpV3ActiveKey = null;
    renderV5RfpackV3();
    toast(`${file.name}: ${data.keys_present_count}/10`, data.overall_exit_code === 0 ? "ok" : "warn");
  } catch (err) {
    toast(err.message || "RFPack v3 inspect failed", "fail");
  }
}

export function bindV5Events() {
  document.querySelectorAll("#v5Tabs [data-v5tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchV5Tab(btn.getAttribute("data-v5tab")));
  });
  $("v5SipiRunBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/sipi", { bit_rate_gbps: 112.0, modulation: "pam4" });
    state.v5SipiResp = res;
    renderV5Sipi();
  });
  $("v5SipiOptBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/sipi", {
      bit_rate_gbps: 112.0,
      modulation: "pam4",
      channel_profile: "lossy",
      optimize_eq: true,
    });
    state.v5SipiResp = res;
    renderV5Sipi();
  });
  $("v5MpOkBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/multiphysics-slice", {
      mode: "valid",
      field: state.v5MpField || "temperature_c",
    });
    state.v5MpResp = res;
    renderV5Multiphysics();
  });
  $("v5MpBadBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/multiphysics-slice", {
      mode: "violation",
      field: state.v5MpField || "multipactor_margin_db",
    });
    state.v5MpField = "multipactor_margin_db";
    document.querySelectorAll("#v5MpFieldSeg [data-mpfield]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-mpfield") === state.v5MpField));
    });
    state.v5MpResp = res;
    renderV5Multiphysics();
  });
  document.querySelectorAll("#v5MpFieldSeg [data-mpfield]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.v5MpField = btn.getAttribute("data-mpfield");
      document.querySelectorAll("#v5MpFieldSeg [data-mpfield]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      if (state.v5MpResp) renderV5Multiphysics();
    });
  });
  $("v5RpV3DemoBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/rfpack-v3-inspect", { mode: "demo" });
    state.v5RpV3Resp = res;
    state.v5RpV3ActiveKey = null;
    renderV5RfpackV3();
  });
  $("v5RpV3BadBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/rfpack-v3-inspect", { mode: "violation" });
    state.v5RpV3Resp = res;
    state.v5RpV3ActiveKey = "multipactor_margin";
    renderV5RfpackV3();
  });
  const drop = $("v5RpV3Drop");
  const fileIn = $("v5RpV3FileIn");
  if (drop && fileIn) {
    drop.addEventListener("click", (e) => {
      if (e.target !== fileIn) fileIn.click();
    });
    fileIn.addEventListener("change", () => {
      if (fileIn.files && fileIn.files[0]) handleRfpackV3Upload(fileIn.files[0]);
      fileIn.value = "";
    });
    ["dragenter", "dragover"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.add("is-drag");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.remove("is-drag");
      })
    );
    drop.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) handleRfpackV3Upload(f);
    });
  }
  $("v5PdnRunBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/pdn", { vdd_v: 1.0, delta_i_max_a: 10.0, ripple_pct: 5.0 });
    renderJsonBox("v5PdnOut", res);
  });
  $("v5XpOkBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/xparam", { mode: "valid" });
    renderJsonBox("v5XpOut", res);
  });
  $("v5XpBadBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/xparam", { mode: "violation" });
    renderJsonBox("v5XpOut", res);
  });
  $("v5FleetRunBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/fleet", { min_yield: 0.9, u_std: 0.25 });
    renderJsonBox("v5FleetOut", res);
  });
  $("v5FpFeasBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/formal-proof", { mode: "feasible" });
    renderJsonBox("v5FpOut", res);
  });
  $("v5FpInfeasBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/formal-proof", { mode: "infeasible" });
    renderJsonBox("v5FpOut", res);
  });
}
