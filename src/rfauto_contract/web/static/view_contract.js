/* rfauto · Contract v2.0.0 — YAML Verifier, PVT Batch Yield, 6-Control Self-Test & 2,581+ Corpus */

import { getJson, postJson } from "./api.js";
import { renderCornerEnvelopeSvg } from "./bench_tools.js";
import {
  $,
  BATCH_DEMO_CORNERS,
  BATCH_DEMO_YAML,
  BATCH_PVT20_YAML,
  esc,
  fmtNum,
  state,
  stCls,
  stTxt,
  t,
  toast,
} from "./state.js";
import { renderSplotSvg } from "./viz.js";

export function renderYamlResult() {
  const data = state.yamlResp;
  if (!data || !data.report) return;
  const rep = data.report;
  const cls = stCls(rep.overall_status);
  const exitNote = rep.exit_code != null ? ` · exit ${rep.exit_code}` : "";
  $("yamlVerdict").innerHTML =
    `<div class="rf-verdict rf-verdict--${cls}">` +
    `<span class="rf-verdict__dot"></span><div class="rf-verdict__body">` +
    `<div class="rf-verdict__title">${esc(stTxt(rep.overall_status))} · ${esc(rep.contract_name || "")}${esc(exitNote)}</div>` +
    `<div class="rf-verdict__msg">${(rep.results || []).length} checks evaluated</div>` +
    `</div></div>`;
  $("yamlOut").textContent = JSON.stringify(rep, null, 2);
  const mHost = $("yamlMaskHost");
  if (data.charts && Array.isArray(data.charts.freq_ghz) && data.charts.freq_ghz.length) {
    const masks = Array.isArray(data.charts.masks) ? data.charts.masks : [];
    const pairs = data.charts.pairs || {};
    const wanted = new Set();
    masks.forEach((m) => {
      if (m.pair) wanted.add(String(m.pair).toUpperCase());
    });
    if (!wanted.size) {
      wanted.add("S11");
      if (pairs.S21 || data.charts.s21_db) wanted.add("S21");
    }
    const palette = {
      S11: "var(--s11)",
      S21: "var(--s21)",
      S12: "var(--s12)",
      S22: "var(--s22)",
    };
    const traces = [];
    wanted.forEach((k) => {
      const arr =
        (pairs[k] && Array.isArray(pairs[k].mag_db) && pairs[k].mag_db) ||
        (k === "S11" && Array.isArray(data.charts.s11_db) && data.charts.s11_db) ||
        (k === "S21" && Array.isArray(data.charts.s21_db) && data.charts.s21_db) ||
        null;
      if (arr && arr.length) {
        traces.push({ name: k, color: palette[k] || "var(--copper)", y: arr });
      }
    });
    if (traces.length && masks.length) {
      mHost.hidden = false;
      mHost.innerHTML = renderSplotSvg({
        freqGhz: data.charts.freq_ghz,
        traces,
        masks,
        splitPanes: traces.length > 1,
        yLabel: "dB",
        width: 560,
        height: traces.length > 1 ? 260 : 220,
      });
    } else {
      mHost.hidden = true;
    }
  } else {
    mHost.hidden = true;
  }
}

export async function runYamlVerify() {
  const contract_yaml = $("yamlInput").value.trim();
  const ds = $("yamlDataset").value.trim();
  if (!contract_yaml) return;
  toast(t("toast_loading"));
  try {
    state.yamlResp = await postJson("/api/verify", {
      contract_yaml,
      ...(ds ? { dataset: ds } : {}),
    });
    renderYamlResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}

export function addMaskRuleToYaml() {
  const pair = $("mbPair").value;
  const fLo = Number($("mbFlo").value);
  const fHi = Number($("mbFhi").value);
  const op = $("mbOp").value;
  const lim = Number($("mbLim").value);
  if (!Number.isFinite(fLo) || !Number.isFinite(fHi) || fHi <= fLo || !Number.isFinite(lim)) {
    toast("Invalid mask band or limit (require f_hi > f_lo)", "warn");
    return;
  }
  let cur = $("yamlInput").value;
  const baseId = `mask_${pair.toLowerCase()}_${Math.round(fLo)}`;
  let id = baseId;
  let seq = 2;
  while (new RegExp(`\\bid\\s*:\\s*${id}\\b`).test(cur)) {
    id = `${baseId}_${seq++}`;
  }
  const lineBody =
    pair === "NFmin"
      ? `- {id: ${id}, metric: nfmin_db, band: ["${fLo} GHz", "${fHi} GHz"], op: "${op}", limit: "${lim} dB"}`
      : `- {id: ${id}, metric: s_db, port_out: ${pair[1]}, port_in: ${pair[2]}, band: ["${fLo} GHz", "${fHi} GHz"], op: "${op}", limit: "${lim} dB"}`;
  const m = cur.match(/(^specs:\s*\n)([ \t]*)-/m);
  if (m) {
    const indent = m[2];
    cur = cur.replace(m[1], `${m[1]}${indent}${lineBody}\n`);
  } else if (/^specs:/m.test(cur)) {
    cur = cur.replace(/^specs:.*$/m, `specs:\n  ${lineBody}`);
  } else {
    cur += `\nspecs:\n  ${lineBody}\n`;
  }
  $("yamlInput").value = cur;
  runYamlVerify();
}

export function renderBatchResult() {
  const d = state.batchResp;
  if (!d) return;
  $("batchEmpty").hidden = true;
  $("batchContent").hidden = false;
  const st = d.result?.status || (d.passed_count === d.total_count ? "PASS" : "FAIL");
  $("batchVerdict").innerHTML =
    `<div class="rf-verdict rf-verdict--${stCls(st)}">` +
    `<span class="rf-verdict__dot"></span><div class="rf-verdict__body">` +
    `<div class="rf-verdict__title">${esc(stTxt(st))} · ${d.passed_count}/${d.total_count} Corners Passed</div>` +
    `<div class="rf-verdict__msg">Worst corner: ${esc(d.worst_corner || "—")} (${fmtNum(d.worst_margin)} dB)</div>` +
    `</div></div>`;
  $("btYield").textContent = `${(Number(d.yield_rate || 0) * 100).toFixed(1)}%`;
  $("btLcb").textContent = d.yield_lcb_95 != null ? `${(Number(d.yield_lcb_95) * 100).toFixed(1)}%` : "—";
  $("btCpk").textContent = d.cpk != null ? Number(d.cpk).toFixed(2) : "—";
  $("btWorst").textContent = d.worst_margin != null ? `${Number(d.worst_margin).toFixed(2)} dB` : "—";
  $("batchCloudHost").innerHTML = renderCornerEnvelopeSvg(d, state.batchPair, 880, 280);
  $("batchTableWrap").innerHTML =
    `<table class="rf-table"><thead><tr>` +
    `<th>${esc(t("th_corner"))}</th><th>${esc(t("th_status"))}</th>` +
    `<th class="rf-td--num">${esc(t("th_worst_mgn"))}</th></tr></thead><tbody>` +
    (d.envelopes || [])
      .map(
        (e) =>
          `<tr><td class="rf-num">${esc(e.corner)}</td>` +
          `<td><span class="rf-badge rf-badge--${e.passed ? "ok" : "err"}">${esc(e.passed ? t("st_pass") : t("st_fail"))}</span></td>` +
          `<td class="rf-td--num rf-num">${e.worst_margin != null ? `${Number(e.worst_margin).toFixed(3)} dB` : "—"}</td></tr>`
      )
      .join("") +
    `</tbody></table>`;
}

export async function runBatchDemo() {
  toast(t("toast_loading"));
  try {
    state.batchResp = await postJson("/api/batch", {
      contract_yaml: BATCH_DEMO_YAML,
      datasets: BATCH_DEMO_CORNERS,
    });
    renderBatchResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}

export async function runBatchPvt20() {
  const fam = state.dsCornerFamilies && state.dsCornerFamilies.n77_bpf_5g;
  if (!fam || !fam.length) {
    toast("n77_bpf_5g corner family not loaded yet", "warn");
    return;
  }
  toast(t("toast_loading"));
  try {
    state.batchResp = await postJson("/api/batch", {
      contract_yaml: BATCH_PVT20_YAML,
      datasets: fam,
    });
    renderBatchResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}

export async function runBatchUploads(files) {
  const list = Array.from(files || []).slice(0, 32);
  if (!list.length) return;
  const uploads = await Promise.all(
    list.map(
      (file) =>
        new Promise((resolve) => {
          const r = new FileReader();
          r.onload = () => resolve({ filename: file.name, content: String(r.result || "") });
          r.readAsText(file);
        })
    )
  );
  toast(t("toast_loading"));
  try {
    state.batchResp = await postJson("/api/batch", {
      contract_yaml: $("yamlInput").value.trim() || BATCH_DEMO_YAML,
      uploads,
    });
    renderBatchResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}

export function renderSelfTestResult() {
  const host = $("selfTestOut");
  const d = state.selfTestResp;
  if (!host || !d) return;
  host.innerHTML =
    `<div class="rf-verdict rf-verdict--${d.passed ? "ok" : "err"}">` +
    `<span class="rf-verdict__dot"></span><div class="rf-verdict__body">` +
    `<div class="rf-verdict__title">${esc(d.passed ? "PASS" : "FAIL")} · ${d.passed_count}/${d.total_count} Physics Controls Verified</div>` +
    `</div></div>` +
    `<div class="nx-selftest-grid">` +
    (d.controls || [])
      .map((c) => {
        const title = state.lang === "zh" ? c.title_zh : c.title_en;
        return (
          `<div class="nx-selftest-item">` +
          `<div><b>${esc(title)}</b><small>expected: ${esc(c.expected)} · actual: ${esc(c.actual)}</small></div>` +
          `<span class="rf-badge rf-badge--${c.ok ? "ok" : "err"}">${c.ok ? "OK" : "ERR"}</span>` +
          `</div>`
        );
      })
      .join("") +
    `</div>`;
}

export async function runSelfTest() {
  toast(t("toast_loading"));
  try {
    state.selfTestResp = await postJson("/api/self-test", {});
    renderSelfTestResult();
    toast(`Self-Test: ${state.selfTestResp.passed_count}/${state.selfTestResp.total_count} PASS`, "ok");
  } catch (err) {
    toast(err.message, "fail");
  }
}

function originBadgeHtml(origin) {
  if (origin === "real_measured_opensource") {
    return `<span class="nx-origin-tag nx-origin-tag--real">${esc(t("origin_real"))}</span>`;
  }
  if (origin === "adversarial_control") {
    return `<span class="nx-origin-tag nx-origin-tag--adv">${esc(t("origin_adv"))}</span>`;
  }
  return `<span class="nx-origin-tag">${esc(t("origin_phys"))}</span>`;
}

export function renderCategoryChips() {
  const host = $("dsCatChips");
  if (!host) return;
  const cats = Object.entries(state.categories || {}).sort((a, b) => b[1] - a[1]);
  const pills = [{ key: "", label: `${t("opt_all_cat")}` }].concat(
    cats.slice(0, 10).map(([k, v]) => ({ key: k, label: `${k} (${v})` }))
  );
  host.innerHTML = pills
    .map(
      (p) =>
        `<button type="button" class="rf-chip" data-cat="${esc(p.key)}" aria-pressed="${state.dsCat === p.key}">${esc(p.label)}</button>`
    )
    .join("");
  host.querySelectorAll("[data-cat]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dsCat = btn.getAttribute("data-cat");
      state.dsPage = 1;
      renderCategoryChips();
      fetchDatasetsPage();
    });
  });
}

export function renderDatasetRows(handlers) {
  const tbody = $("dsRows");
  if (!tbody) return;
  tbody.innerHTML = state.datasetsPage
    .map((d) => {
      const origin = d.source_origin || "real_measured_opensource";
      const band = d.f_max_ghz != null ? ` · ${d.f_min_ghz ?? 0}–${d.f_max_ghz} GHz` : "";
      const nBadge = d.has_noise ? ` <span class="nx-origin-tag">NF</span>` : "";
      return (
        `<tr><td class="rf-num">${esc(d.filename)}${nBadge}<div class="rf-card__sub">${esc(d.description || "")}${esc(band)}</div></td>` +
        `<td>${esc(d.category || "")}${originBadgeHtml(origin)}</td>` +
        `<td class="rf-td--num rf-num">${d.n_ports}P</td>` +
        `<td class="rf-td--num rf-num">${d.n_freqs}</td>` +
        `<td class="rf-td--tight"><div class="nx-row" style="gap:4px;flex-wrap:nowrap;white-space:nowrap">` +
        `<button type="button" class="rf-btn rf-btn--sm" data-ds-insp="${esc(d.filename)}">${esc(t("act_inspect"))}</button>` +
        `<button type="button" class="rf-btn rf-btn--sm rf-btn--ghost" data-ds-base="${esc(d.filename)}">${esc(t("act_base"))}</button>` +
        `<button type="button" class="rf-btn rf-btn--sm rf-btn--ghost" data-ds-cand="${esc(d.filename)}">${esc(t("act_cand"))}</button>` +
        `</div></td></tr>`
      );
    })
    .join("");
  tbody.querySelectorAll("[data-ds-insp]").forEach((b) =>
    b.addEventListener("click", () => handlers.onInspect(b.getAttribute("data-ds-insp")))
  );
  tbody.querySelectorAll("[data-ds-base]").forEach((b) =>
    b.addEventListener("click", () => handlers.onBase(b.getAttribute("data-ds-base")))
  );
  tbody.querySelectorAll("[data-ds-cand]").forEach((b) =>
    b.addEventListener("click", () => handlers.onCand(b.getAttribute("data-ds-cand")))
  );
  if ($("dsPagerInfo")) {
    $("dsPagerInfo").textContent = `${state.dsMatched.toLocaleString()} / ${state.dsTotalAvailable.toLocaleString()} · Page ${state.dsPage} / ${state.dsTotalPages}`;
  }
  if ($("dsPrevBtn")) $("dsPrevBtn").disabled = state.dsPage <= 1;
  if ($("dsNextBtn")) $("dsNextBtn").disabled = state.dsPage >= state.dsTotalPages;
}

let _dsHandlers = { onInspect: () => {}, onBase: () => {}, onCand: () => {} };
export function setDatasetHandlers(handlers) {
  _dsHandlers = handlers;
}

export async function fetchDatasetsPage() {
  const params = new URLSearchParams();
  params.set("page", String(state.dsPage));
  params.set("page_size", String(state.dsPageSize));
  const q = ($("dsQuery")?.value || "").trim();
  if (q) params.set("q", q);
  if (state.dsOrigin) params.set("source_origin", state.dsOrigin);
  if (state.dsBand) params.set("band", state.dsBand);
  if (state.dsCat) params.set("category", state.dsCat);
  if (state.dsPort) params.set("n_ports", state.dsPort);
  if (state.dsHasNoise) params.set("has_noise", "1");
  try {
    const data = await getJson(`/api/datasets?${params.toString()}`);
    state.datasetsPage = data.files || [];
    state.dsTotalAvailable = data.total_available || 0;
    state.dsMatched = data.matched || 0;
    state.dsPage = data.page || 1;
    state.dsTotalPages = data.total_pages || 1;
    state.categories = data.categories || {};
    state.dsCornerFamilies = data.corner_families || {};
    renderCategoryChips();
    renderDatasetRows(_dsHandlers);
  } catch (err) {
    toast(err.message, "fail");
  }
}

/* ── Loop Bench v4.0: .rfpack.zip v2 Full-Payload Bundle Inspector ── */
export function renderRfpackResult() {
  const d = state.rfpackResp;
  const empty = $("rfpackEmpty");
  const content = $("rfpackContent");
  if (!empty || !content) return;
  if (!d) {
    empty.hidden = false;
    content.hidden = true;
    return;
  }
  empty.hidden = true;
  content.hidden = false;
  const shaOk = Boolean(d.sha256_verified);
  const keys = Array.isArray(d.payload_keys) ? d.payload_keys : [];
  const v2Keys = (d.summary && Array.isArray(d.summary.v2_present_keys)) ? d.summary.v2_present_keys : [];
  if ($("rpSha")) $("rpSha").textContent = shaOk ? "PASS" : "FAIL";
  if ($("rpKeyCount")) $("rpKeyCount").textContent = String(keys.length);
  if ($("rpV2Count")) $("rpV2Count").textContent = String(v2Keys.length);
  if ($("rpSchema")) $("rpSchema").textContent = String(d.manifest?.schema_version || "1.0");

  $("rfpackVerdict").innerHTML =
    `<div class="rf-verdict rf-verdict--${shaOk ? "ok" : "err"}">` +
    `<span class="rf-verdict__dot"></span><div class="rf-verdict__body">` +
    `<div class="rf-verdict__title">${shaOk ? "VERIFIED" : "HASH MISMATCH"} · ${esc(d.touchstone_name || "bundle")}</div>` +
    `<div class="rf-verdict__msg">SHA-256: ${esc(String(d.touchstone_sha256 || "").slice(0, 24))}… · Keys: ${esc(keys.join(", ") || "none")}</div>` +
    `</div></div>`;

  const payloads = d.payloads || {};
  const cards = keys.map((k) => {
    const val = payloads[k];
    const isV2 = v2Keys.includes(k);
    const badge = isV2 ? `<span class="rf-badge rf-badge--ok">v2</span>` : `<span class="rf-badge rf-badge--muted">v1</span>`;
    const bodyText = JSON.stringify(val, null, 2);
    return (
      `<details class="rf-card" open style="padding:10px 12px">` +
      `<summary style="cursor:pointer;display:flex;align-items:center;gap:8px;font-weight:600;font-size:13px">` +
      `<code>${esc(k)}</code> ${badge}</summary>` +
      `<pre class="nx-pre" style="margin-top:8px;max-height:220px;overflow:auto">${esc(bodyText)}</pre>` +
      `</details>`
    );
  });
  $("rfpackPayloadsHost").innerHTML = cards.join("");
}

export async function runRfpackUpload(file) {
  if (!file) return;
  toast(t("toast_loading"));
  try {
    const buf = await file.arrayBuffer();
    const res = await fetch("/api/rfpack", {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: buf,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    state.rfpackResp = data;
    renderRfpackResult();
  } catch (err) {
    toast(err.message, "fail");
  }
}
