/* Loop Bench v5.0 Suite View: SI/PI PAM4, PDN, X-Param/Load-Pull, Fleet Yield & formal_proof */

import { postJson } from "./api.js";
import { $, esc } from "./state.js";

function renderJsonBox(hostId, data) {
  const el = $(hostId);
  if (!el) return;
  const st = String(data.status || (data.feasible === false ? "FAIL" : "PASS")).toUpperCase();
  const cls =
    st === "PASS"
      ? "pass"
      : st === "FAIL" || st === "HARD_VIOLATION"
        ? "fail"
        : st === "WARN"
          ? "warn"
          : "muted";
  const exitTag =
    data.exit_code !== undefined ? ` · exit=${esc(String(data.exit_code))}` : "";
  el.innerHTML =
    `<div class="nx-row" style="gap:8px;margin-bottom:8px">` +
    `<span class="rf-badge rf-badge--${cls}">${esc(st)}${exitTag}</span>` +
    `<span class="rf-num" style="font-size:12px;color:var(--t2)">${esc(data.message || "")}</span>` +
    `</div>` +
    `<pre class="rf-code-pre">${esc(JSON.stringify(data, null, 2))}</pre>`;
}

export function switchV5Tab(tabId) {
  const tabs = ["sipi", "pdn", "xparam", "fleet", "formal"];
  tabs.forEach((k) => {
    const p = $(`v5Panel-${k}`);
    if (p) p.hidden = k !== tabId;
  });
  document.querySelectorAll("#v5Tabs [data-v5tab]").forEach((b) => {
    b.setAttribute("aria-selected", String(b.getAttribute("data-v5tab") === tabId));
  });
}

export function bindV5Events() {
  document.querySelectorAll("#v5Tabs [data-v5tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchV5Tab(btn.getAttribute("data-v5tab")));
  });
  $("v5SipiRunBtn")?.addEventListener("click", async () => {
    const res = await postJson("/api/sipi", { bit_rate_gbps: 112.0, modulation: "pam4" });
    renderJsonBox("v5SipiOut", res);
  });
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
