/* rfauto · Contract v2.0.0 — Cross-Solver Compare & Arbitration View */

import { postJson } from "./api.js";
import { $, esc, state, stCls, stTxt, t, toast } from "./state.js";
import { buildInterpolatedDiff, renderSplotSvg } from "./viz.js";

export function renderCompareResult() {
  const data = state.cmpResp;
  if (!data) return;
  $("cmpEmpty").hidden = true;
  $("cmpContent").hidden = false;

  const arb = data.arbitration;
  const vEl = $("cmpVerdict");
  const db = $("cmpDelayBadge");
  if (arb) {
    const cls = stCls(arb.status);
    const det = arb.details || {};
    const diagCode = det.diagnostic_code || "";
    const title = `${stTxt(arb.status)}${diagCode ? ` · ${diagCode}` : ""}`;
    const hintHtml = arb.remediation_hint
      ? `<div class="rf-verdict__msg" style="margin-top:3px;color:var(--t3)">${esc(arb.remediation_hint)}</div>`
      : "";
    vEl.innerHTML =
      `<div class="rf-verdict rf-verdict--${cls}">` +
      `<span class="rf-verdict__dot"></span>` +
      `<div class="rf-verdict__body">` +
      `<div class="rf-verdict__title">${esc(title)}</div>` +
      `<div class="rf-verdict__msg">${esc(arb.message || "")}</div>` +
      hintHtml +
      `</div></div>`;
    if (db) {
      const delays = Array.isArray(det.port_delays_ps) ? det.port_delays_ps : [];
      const pols = Array.isArray(det.port_polarity) ? det.port_polarity : [];
      const parts = [];
      delays.forEach((ps, i) => {
        if (ps != null && Math.abs(Number(ps)) > 0.01) {
          parts.push(`P${i + 1}: ${Number(ps).toFixed(2)} ps`);
        }
      });
      pols.forEach((pv, i) => {
        if (Number(pv) < 0) parts.push(`P${i + 1}: 180° flip`);
      });
      if (parts.length) {
        db.hidden = false;
        db.textContent = `${t("cmp_delay_lbl")}: ${parts.join(", ")}`;
      } else {
        db.hidden = true;
      }
    }
  } else {
    vEl.innerHTML = "";
    if (db) db.hidden = true;
  }

  const diff = buildInterpolatedDiff(data.base_charts, data.cand_charts, state.cmpPair);
  if (diff && diff.pair !== state.cmpPair) {
    state.cmpPair = diff.pair;
    document.querySelectorAll("#cmpPairSeg [data-cpair]").forEach((b) => {
      b.setAttribute("aria-pressed", String(b.getAttribute("data-cpair") === state.cmpPair));
    });
  }
  if (!diff) {
    $("ckBand").textContent = "—";
    $("ckMax").textContent = "—";
    $("ckRms").textContent = "—";
    $("cmpOverlayHost").innerHTML = `<div class="rf-empty--inline"><span>No overlapping band</span></div>`;
    $("cmpResidHost").innerHTML = `<div class="rf-empty--inline"><span>—</span></div>`;
  } else {
    $("ckBand").textContent = `${diff.fLo.toFixed(2)}–${diff.fHi.toFixed(2)} GHz`;
    $("ckMax").textContent = `${diff.maxAbs.toFixed(2)} dB`;
    $("ckRms").textContent = `${diff.rms.toFixed(2)} dB`;
    $("cmpOverlayHost").innerHTML = renderSplotSvg({
      freqGhz: diff.freqGhz,
      traces: [
        { name: `Base ${diff.pair}`, color: "var(--copper)", y: diff.baseY },
        { name: `Cand ${diff.pair}`, color: "var(--s21)", y: diff.candY, dash: "5 3" },
      ],
      yLabel: "dB",
      width: 560,
      height: 250,
    });
    $("cmpResidHost").innerHTML = renderSplotSvg({
      freqGhz: diff.freqGhz,
      traces: [{ name: `Δ${diff.pair}`, color: diff.maxAbs > 1.0 ? "var(--fail)" : "var(--pass)", y: diff.deltaY }],
      yLabel: "ΔdB",
      corridorDb: 1.0,
      width: 560,
      height: 250,
    });
  }

  const pm = data.pair_metrics || [];
  const mc = $("cmpMatrixCard");
  if (pm.length) {
    mc.hidden = false;
    $("cmpPairMatrix").innerHTML =
      `<table class="rf-table"><thead><tr>` +
      `<th>${esc(t("th_pair"))}</th>` +
      `<th class="rf-td--num">${esc(t("th_max_diff"))}</th>` +
      `<th class="rf-td--num">${esc(t("th_rms_diff"))}</th>` +
      `<th class="rf-td--num">${esc(t("th_phase_diff"))}</th>` +
      `</tr></thead><tbody>` +
      pm
        .map(
          (r) =>
            `<tr data-pick-cpair="${esc(r.pair)}" style="cursor:pointer">` +
            `<td class="rf-num"><b>${esc(r.pair)}</b></td>` +
            `<td class="rf-td--num rf-num">${Number(r.max_mag_diff_db).toFixed(3)} dB</td>` +
            `<td class="rf-td--num rf-num">${Number(r.rms_mag_diff_db).toFixed(3)} dB</td>` +
            `<td class="rf-td--num rf-num">${Number(r.max_phase_diff_deg).toFixed(2)}°</td></tr>`
        )
        .join("") +
      `</tbody></table>`;
    $("cmpPairMatrix")
      .querySelectorAll("[data-pick-cpair]")
      .forEach((tr) => {
        tr.addEventListener("click", () => {
          state.cmpPair = tr.getAttribute("data-pick-cpair");
          document.querySelectorAll("#cmpPairSeg [data-cpair]").forEach((b) => {
            b.setAttribute("aria-pressed", String(b.getAttribute("data-cpair") === state.cmpPair));
          });
          renderCompareResult();
        });
      });
  } else {
    mc.hidden = true;
  }
}

export async function runCompare() {
  const baseName = $("cmpBase").value.trim();
  const candName = $("cmpCand").value.trim();
  const base = state.cmpBaseUpload || (baseName ? { dataset: baseName } : null);
  const candidate = state.cmpCandUpload || (candName ? { dataset: candName } : null);
  if (!base || !candidate) {
    toast(t("toast_need_pair"), "warn");
    return;
  }
  toast(t("toast_loading"));
  try {
    state.cmpResp = await postJson("/api/diff", { base, candidate, arbitrate: true });
    renderCompareResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}
