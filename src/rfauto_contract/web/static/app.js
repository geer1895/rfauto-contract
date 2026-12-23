/* rfauto · Contract v2.0.0 — Modular Loop Bench v5.0 Orchestrator */

import { getJson, postJson } from "./api.js";
import { exportSvgStandalone } from "./bench_tools.js";
import { createSpotlightGuide } from "./guide.js";
import {
  $,
  BAD_YAML,
  esc,
  GOOD_YAML,
  MASK_YAML,
  readUploadedFile,
  state,
  stCls,
  stTxt,
  t,
  toast,
  wireDropzone,
} from "./state.js";
import {
  renderBoundForm,
  renderBoundList,
  renderBoundResult,
  renderCascadeBuilder,
  renderFeasibilityPolytope,
  renderLinkBudgetResult,
  runCascadeCompute,
  runFeasibilityDemo,
  runLinkBudgetDemo,
  selectBound,
  evaluateActiveBound,
} from "./view_bounds.js";
import { renderCompareResult, runCompare } from "./view_compare.js";
import {
  addMaskRuleToYaml,
  fetchDatasetsPage,
  renderBatchResult,
  renderCategoryChips,
  renderDatasetRows,
  renderRfpackResult,
  renderSelfTestResult,
  renderYamlResult,
  runBatchDemo,
  runBatchPvt20,
  runBatchUploads,
  runRfpackUpload,
  runSelfTest,
  runYamlVerify,
  setDatasetHandlers,
} from "./view_contract.js";
import { renderShowcase, updateHomeKpis } from "./view_home.js";
import { bindV5Events, renderV5Multiphysics, renderV5RfpackV3, renderV5Sipi } from "./view_v5.js";
import {
  renderInspectChecks,
  renderInspectPlots,
  renderLMatchResult,
  runDiagnose,
  runLMatch,
  toggleMemoryTrace,
} from "./view_inspect.js";

let guide = null;

function applyTheme(theme) {
  const root = document.documentElement;
  root.classList.add("is-theme-switching");
  state.theme = theme === "light" || theme === "paper" ? "light" : "dark";
  root.setAttribute("data-theme", state.theme);
  void root.offsetHeight;
  requestAnimationFrame(() => root.classList.remove("is-theme-switching"));
  try {
    localStorage.setItem("rfauto_theme", state.theme);
  } catch {
    // ignore storage errors
  }
  document.querySelectorAll("#themePill [data-theme-set]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(btn.getAttribute("data-theme-set") === state.theme));
  });
}

function applyInspectorState() {
  const app = $("nxApp");
  const btn = $("inspToggle");
  if (!app) return;
  app.classList.toggle("is-insp-collapsed", state.inspCollapsed);
  if (btn) {
    btn.setAttribute("aria-expanded", String(!state.inspCollapsed));
    btn.setAttribute("title", state.inspCollapsed ? t("insp_expand_aria") : t("insp_collapse_aria"));
    btn.textContent = state.inspCollapsed ? "<" : ">";
  }
}

function applyQuickGuideState() {
  let dismissed = false;
  try {
    dismissed = localStorage.getItem("rfauto_guide_dismissed") === "1";
  } catch {
    dismissed = false;
  }
  if ($("homeQuickGuide")) $("homeQuickGuide").hidden = dismissed;
  if ($("reopenGuideBtn")) $("reopenGuideBtn").hidden = !dismissed;
}

function goWs(ws, pushUrl = true) {
  const valid = ["home", "inspect", "bounds", "compare", "contract", "v5"];
  const target = valid.includes(ws) ? ws : "home";
  state.ws = target;
  document.body.setAttribute("data-ws", target);
  valid.forEach((v) => {
    const sec = $(`view-${v}`);
    if (sec) sec.hidden = v !== target;
  });
  document.querySelectorAll("[data-ws-btn]").forEach((btn) => {
    const match = btn.getAttribute("data-ws-btn") === target;
    if (match) btn.setAttribute("aria-current", "page");
    else btn.removeAttribute("aria-current");
  });
  if (pushUrl) {
    const url = new URL(window.location.href);
    url.searchParams.set("ws", target);
    window.history.replaceState({}, "", url.toString());
  }
  window.scrollTo(0, 0);
}

function switchBenchTab(tabId) {
  state.benchTab = tabId;
  document.querySelectorAll("#benchTabs [data-btab]").forEach((b) => {
    const act = b.getAttribute("data-btab") === tabId;
    b.setAttribute("aria-selected", String(act));
    const panel = $(`btab-${b.getAttribute("data-btab")}`);
    if (panel) panel.hidden = !act;
  });
}

function switchCntTab(tabId) {
  state.cntTab = tabId;
  document.querySelectorAll("#cntTabs [data-ctab]").forEach((b) => {
    b.setAttribute("aria-selected", String(b.getAttribute("data-ctab") === tabId));
  });
  $("cntSinglePanel").hidden = tabId !== "single";
  $("cntBatchPanel").hidden = tabId !== "batch";
  if ($("cntRfpackPanel")) $("cntRfpackPanel").hidden = tabId !== "rfpack";
}

function renderInspector() {
  const rep = state.report;
  const ch = state.charts;
  if (!rep || !ch) return;
  $("riBadgeWrap").innerHTML = `<span class="rf-badge rf-badge--${stCls(rep.overall_status)}">${esc(stTxt(rep.overall_status))}</span>`;
  $("riName").textContent = state.inspectName || "—";
  $("riShape").textContent = `${ch.n_ports}P / ${ch.freq_ghz?.length || 0}`;
  const fg = ch.freq_ghz || [];
  $("riBand").textContent = fg.length ? `${fg[0].toFixed(2)}–${fg[fg.length - 1].toFixed(2)} GHz` : "—";

  const byId = {};
  (rep.results || []).forEach((r) => {
    byId[r.rule_id] = String(r.status || "").toUpperCase();
  });
  const keys = [
    ["checks.forensics.integrity", t("led_integrity")],
    ["checks.forensics.passivity", t("led_passivity")],
    ["checks.forensics.reciprocity", t("led_reciprocity")],
    ["checks.causality", t("led_causality")],
  ];
  $("riLeds").innerHTML = keys
    .map(([k, lbl]) => {
      const s = byId[k] || "IDLE";
      const led =
        s === "PASS"
          ? "ok"
          : s === "FAIL" || s === "ERROR"
            ? "fail"
            : s === "WARN"
              ? "warn"
              : s === "OUT_OF_SCOPE"
                ? "oos"
                : "idle";
      return `<div class="nx-led-item"><span class="nx-led nx-led--${led}"></span><span>${esc(lbl)}</span></div>`;
    })
    .join("");
}

function renderGlossary() {
  const q = ($("glossarySearch")?.value || "").trim().toLowerCase();
  const list = (state.bundle.glossary || []).filter((g) => {
    if (!q) return true;
    return `${g.term_zh} ${g.term_en} ${g.desc_zh} ${g.desc_en}`.toLowerCase().includes(q);
  });
  $("glossaryBody").innerHTML = list
    .map(
      (g) =>
        `<div class="nx-glossary-item"><b>${esc(state.lang === "zh" ? g.term_zh : g.term_en)}</b>` +
        `<p>${esc(state.lang === "zh" ? g.desc_zh : g.desc_en)}</p></div>`
    )
    .join("");
}

function applyI18n() {
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.getAttribute("data-i18n"));
  });
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => {
    el.setAttribute("placeholder", t(el.getAttribute("data-i18n-ph")));
  });
  document.querySelectorAll("[data-i18n-title]").forEach((el) => {
    el.setAttribute("title", t(el.getAttribute("data-i18n-title")));
  });
  renderShowcase(loadInspectSample);
  updateHomeKpis();
  renderGlossary();
  renderBoundList();
  renderCategoryChips();
  if (state.catalog && state.activeBoundKey) {
    const b = state.catalog.bounds.find((x) => x.short_key === state.activeBoundKey);
    if (b) {
      const name = state.bundle.ruleLabels[b.short_key]?.[state.lang] || b.short_key;
      $("boundActiveTitle").textContent = `${name}${b.has_pareto ? " ★" : ""}`;
      try {
        renderBoundForm(b.short_key, JSON.parse($("boundJson").value || "{}"));
      } catch {
        // ignore invalid json
      }
    }
  }
  if (state.charts) {
    renderInspectPlots();
    renderInspectChecks();
    renderInspector();
  }
  if (state.lmatchResp) renderLMatchResult();
  if (state.cmpResp) renderCompareResult();
  if (state.yamlResp) renderYamlResult();
  if (state.batchResp) renderBatchResult();
  if (state.selfTestResp) renderSelfTestResult();
  if (state.budgetResp) renderLinkBudgetResult();
  if (state.feasResp) renderFeasibilityPolytope();
  if (state.rfpackResp) renderRfpackResult();
  if (state.v5SipiResp) renderV5Sipi();
  if (state.v5MpResp) renderV5Multiphysics();
  if (state.v5RpV3Resp) renderV5RfpackV3();
  renderDatasetRows(_dsHandlers);
  if (guide && guide.isOpen()) guide.refresh();
}

async function loadInspectSample(filename, origin = "vna_measurement") {
  state.origin = origin;
  document.querySelectorAll("#originSeg [data-origin-val]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.getAttribute("data-origin-val") === origin));
  });
  if ($("inspectDataset")) $("inspectDataset").value = filename;
  goWs("inspect");
  await runDiagnose({ dataset: filename }, filename, renderInspector);
}

const _dsHandlers = {
  onInspect: (fn) => loadInspectSample(fn, "em_simulation"),
  onBase: (fn) => {
    state.cmpBaseUpload = null;
    $("cmpBase").value = fn;
    goWs("compare");
    toast(`Base = ${fn}`);
  },
  onCand: (fn) => {
    state.cmpCandUpload = null;
    $("cmpCand").value = fn;
    goWs("compare");
    toast(`Cand = ${fn}`);
  },
};

async function exportReport(format) {
  if (!state.inspectPayload) {
    toast(t("toast_need_file"), "warn");
    return;
  }
  try {
    const res = await postJson("/api/export", { ...state.inspectPayload, format, origin: state.origin });
    const blob = new Blob([res.content], {
      type: format === "html" ? "text/html;charset=utf-8" : "text/yaml;charset=utf-8",
    });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = res.filename || `rfauto_export.${format}`;
    a.click();
    URL.revokeObjectURL(a.href);
    toast(t("toast_exported"), "ok");
  } catch (err) {
    toast(err.message, "fail");
  }
}

async function bridgeInspectToContract() {
  if (!state.inspectPayload) {
    toast(t("toast_need_file"), "warn");
    return;
  }
  try {
    const res = await postJson("/api/export", { ...state.inspectPayload, format: "yaml", origin: state.origin });
    $("yamlInput").value = res.content;
    if (state.inspectPayload.dataset) $("yamlDataset").value = state.inspectPayload.dataset;
    switchCntTab("single");
    goWs("contract");
    await runYamlVerify();
  } catch (err) {
    toast(err.message, "fail");
  }
}

/* ── Async Global Command Palette (Ctrl+K over 2,581+ datasets + 40 rules) ── */
let _searchSeq = 0;
function openPalette() {
  state.paletteOpen = true;
  $("paletteBackdrop").hidden = false;
  $("globalSearch").value = "";
  $("globalSearch").focus();
  renderSearchResults("");
}

function closePalette() {
  state.paletteOpen = false;
  $("paletteBackdrop").hidden = true;
  state.searchCursor = -1;
}

async function renderSearchResults(raw) {
  const q = raw.trim().toLowerCase();
  const seq = ++_searchSeq;
  const flat = [];
  const sections = [];

  // 1. Rules (instant local)
  const rules = (state.catalog?.bounds || []).filter((b) => {
    const nm = state.bundle.ruleLabels[b.short_key]?.[state.lang] || "";
    return !q || b.short_key.toLowerCase().includes(q) || nm.toLowerCase().includes(q);
  });
  if (rules.length) {
    sections.push({
      title: t("search_grp_rule"),
      items: rules.slice(0, 6).map((b) => ({
        label: state.bundle.ruleLabels[b.short_key]?.[state.lang] || b.short_key,
        sub: b.short_key,
        run: () => {
          closePalette();
          goWs("bounds");
          selectBound(b.short_key);
        },
      })),
    });
  }

  // 2. Async server search across all 2,581+ datasets
  try {
    const dsData = await getJson(`/api/datasets?q=${encodeURIComponent(q)}&page=1&page_size=10`);
    if (seq !== _searchSeq) return;
    const dsFiles = dsData.files || [];
    if (dsFiles.length) {
      sections.push({
        title: t("search_grp_ds"),
        items: dsFiles.map((d) => ({
          label: d.filename,
          sub: `${d.n_ports}P · ${d.n_freqs} pts · ${d.category}`,
          run: () => {
            closePalette();
            loadInspectSample(d.filename, "em_simulation");
          },
        })),
      });
    }
  } catch {
    // ignore transient search errors
  }

  // 3. Glossary
  if (q) {
    const gHits = (state.bundle.glossary || [])
      .filter((g) => `${g.term_zh} ${g.term_en}`.toLowerCase().includes(q))
      .slice(0, 3);
    if (gHits.length) {
      sections.push({
        title: t("search_grp_term"),
        items: gHits.map((g) => ({
          label: state.lang === "zh" ? g.term_zh : g.term_en,
          sub: state.lang === "zh" ? g.desc_zh : g.desc_en,
          run: () => {
            closePalette();
            $("glossaryDrawer").hidden = false;
            $("glossarySearch").value = q;
            renderGlossary();
          },
        })),
      });
    }
  }

  const menu = $("searchMenu");
  if (!sections.length) {
    state.searchMatches = [];
    state.searchCursor = -1;
    menu.innerHTML = `<div class="nx-palette__empty">${esc(t("search_empty"))}</div>`;
    return;
  }
  menu.innerHTML = sections
    .map((sec) => {
      const rows = sec.items
        .map((it) => {
          const i = flat.length;
          flat.push(it);
          return (
            `<button type="button" class="nx-palette__item${i === 0 ? " is-active" : ""}" data-pidx="${i}">` +
            `<b>${esc(it.label)}</b><small>${esc(it.sub)}</small></button>`
          );
        })
        .join("");
      return `<div class="nx-palette__grp">${esc(sec.title)}</div>${rows}`;
    })
    .join("");
  state.searchMatches = flat;
  state.searchCursor = flat.length ? 0 : -1;
  menu.querySelectorAll("[data-pidx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.getAttribute("data-pidx"));
      state.searchMatches[idx]?.run();
    });
  });
}

async function boot() {
  setDatasetHandlers(_dsHandlers);
  try {
    const savedTheme = localStorage.getItem("rfauto_theme");
    if (savedTheme) applyTheme(savedTheme);
    const savedLang = localStorage.getItem("rfauto_lang");
    if (savedLang === "en" || savedLang === "zh") state.lang = savedLang;
  } catch {
    // ignore
  }
  applyInspectorState();
  applyQuickGuideState();

  const [bundle, catalog, showcase, health] = await Promise.all([
    getJson("/api/i18n"),
    getJson("/api/catalog"),
    getJson("/api/showcase"),
    getJson("/api/health").catch(() => null),
  ]);
  state.bundle = bundle;
  state.catalog = catalog;
  state.showcase = showcase.items || [];

  await fetchDatasetsPage();
  applyI18n();
  if (health && health.version) {
    const verEl = $("footVer");
    if (verEl) verEl.textContent = `v${health.version} · Bench Dark / Lab Paper`;
  }
  $("yamlInput").value = MASK_YAML;
  $("yamlDataset").value = "data_ring_slot.s2p";
  selectBound(state.activeBoundKey);

  // URL workspace param
  const initWs = new URL(window.location.href).searchParams.get("ws");
  if (initWs) goWs(initWs, false);

  // Navigation & header controls
  document.querySelectorAll("[data-ws-btn]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      goWs(btn.getAttribute("data-ws-btn"));
    });
  });
  document.querySelectorAll("[data-jump-bound]").forEach((btn) => {
    btn.addEventListener("click", () => {
      goWs("bounds");
      selectBound(btn.getAttribute("data-jump-bound"));
    });
  });
  document.querySelectorAll("#themePill [data-theme-set]").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.getAttribute("data-theme-set")));
  });
  $("langBtn").addEventListener("click", () => {
    state.lang = state.lang === "zh" ? "en" : "zh";
    try {
      localStorage.setItem("rfauto_lang", state.lang);
    } catch {
      // ignore
    }
    applyI18n();
  });
  $("inspToggle").addEventListener("click", () => {
    state.inspCollapsed = !state.inspCollapsed;
    applyInspectorState();
  });
  $("dismissGuideBtn")?.addEventListener("click", () => {
    try {
      localStorage.setItem("rfauto_guide_dismissed", "1");
    } catch {
      // ignore
    }
    applyQuickGuideState();
  });
  $("reopenGuideBtn")?.addEventListener("click", () => {
    try {
      localStorage.removeItem("rfauto_guide_dismissed");
    } catch {
      // ignore
    }
    applyQuickGuideState();
  });
  $("glossaryBtn").addEventListener("click", () => {
    $("glossaryDrawer").hidden = !$("glossaryDrawer").hidden;
  });
  $("glossaryClose").addEventListener("click", () => {
    $("glossaryDrawer").hidden = true;
  });
  $("glossarySearch").addEventListener("input", renderGlossary);

  // Home self-test jump CTA
  $("homeSelfTestBtn")?.addEventListener("click", () => {
    goWs("contract");
    runSelfTest();
    $("selfTestCard")?.scrollIntoView({ behavior: "smooth", block: "center" });
  });

  // Spotlight Guide (6-step full v2.0.0 walkthrough)
  guide = createSpotlightGuide({
    t,
    goWs,
    loadSample: loadInspectSample,
    ensureInspectLoaded: async () => {
      if (!state.report) {
        await loadInspectSample("BFU520_05V0_010mA_NF_SP.s2p", "vna_measurement");
      }
    },
    showInspectSmatrix: () => {
      switchBenchTab("smatrix");
      $("btab-smatrix")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    },
    jumpBound: (key) => {
      goWs("bounds");
      return selectBound(key);
    },
    runSelfTest: () => runSelfTest(),
    getInspectorCollapsed: () => state.inspCollapsed,
    setInspectorExpanded: (exp) => {
      state.inspCollapsed = !exp;
      applyInspectorState();
    },
  });
  $("guideBtn").addEventListener("click", () => guide.toggle());

  // Command palette
  $("globalSearchTrigger").addEventListener("click", openPalette);
  $("paletteCloseBtn").addEventListener("click", closePalette);
  $("paletteBackdrop").addEventListener("click", (e) => {
    if (e.target === $("paletteBackdrop")) closePalette();
  });
  let sTimer = null;
  $("globalSearch").addEventListener("input", (e) => {
    clearTimeout(sTimer);
    sTimer = setTimeout(() => renderSearchResults(e.target.value), 80);
  });
  $("globalSearch").addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown" && state.searchMatches.length) {
      e.preventDefault();
      state.searchCursor = (state.searchCursor + 1) % state.searchMatches.length;
    } else if (e.key === "ArrowUp" && state.searchMatches.length) {
      e.preventDefault();
      state.searchCursor = (state.searchCursor - 1 + state.searchMatches.length) % state.searchMatches.length;
    } else if (e.key === "Enter" && state.searchCursor >= 0) {
      e.preventDefault();
      state.searchMatches[state.searchCursor]?.run();
      return;
    } else {
      return;
    }
    document.querySelectorAll("#searchMenu .nx-palette__item").forEach((el, i) => {
      el.classList.toggle("is-active", i === state.searchCursor);
    });
  });

  // Global keyboard shortcuts
  window.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    const typing = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      openPalette();
      return;
    }
    if (e.key === "Escape") {
      if (state.paletteOpen) closePalette();
      $("glossaryDrawer").hidden = true;
      return;
    }
    if (typing) return;
    const map = { 0: "home", 1: "inspect", 2: "bounds", 3: "compare", 4: "contract" };
    if (map[e.key]) goWs(map[e.key]);
    if (e.key.toLowerCase() === "t") applyTheme(state.theme === "dark" ? "light" : "dark");
  });

  // Dropzones
  const handleFileInspect = (file) =>
    readUploadedFile(file, (txt) => {
      goWs("inspect");
      runDiagnose({ filename: file.name, content: txt }, file.name, renderInspector);
    });
  wireDropzone($("homeDrop"), $("homeFileIn"), handleFileInspect);
  wireDropzone($("inspectDrop"), $("inspectFileIn"), handleFileInspect);
  wireDropzone($("cmpBaseDrop"), $("cmpBaseFile"), (file) =>
    readUploadedFile(file, (txt) => {
      state.cmpBaseUpload = { filename: file.name, content: txt };
      $("cmpBase").value = file.name;
    })
  );
  wireDropzone($("cmpCandDrop"), $("cmpCandFile"), (file) =>
    readUploadedFile(file, (txt) => {
      state.cmpCandUpload = { filename: file.name, content: txt };
      $("cmpCand").value = file.name;
    })
  );
  wireDropzone($("batchDrop"), $("batchFilesIn"), runBatchUploads, true);
  if ($("rfpackDrop") && $("rfpackFileIn")) {
    wireDropzone($("rfpackDrop"), $("rfpackFileIn"), runRfpackUpload);
  }

  // Inspect controls
  document.querySelectorAll("#originSeg [data-origin-val]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.origin = btn.getAttribute("data-origin-val");
      document.querySelectorAll("#originSeg [data-origin-val]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
    });
  });
  $("runInspectBtn").addEventListener("click", () => {
    const ds = $("inspectDataset").value.trim();
    if (!ds) {
      toast(t("toast_need_file"), "warn");
      return;
    }
    runDiagnose({ dataset: ds }, ds, renderInspector);
  });
  document.querySelectorAll("#inspectEmpty [data-sample]").forEach((btn) => {
    btn.addEventListener("click", () =>
      loadInspectSample(btn.getAttribute("data-sample"), btn.getAttribute("data-origin") || "vna_measurement")
    );
  });
  document.querySelectorAll("#splitSeg [data-split]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.splitPanes = btn.getAttribute("data-split") === "1";
      document.querySelectorAll("#splitSeg [data-split]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      renderInspectPlots();
    });
  });
  document.querySelectorAll("#modeSeg [data-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.getAttribute("data-mode");
      document.querySelectorAll("#modeSeg [data-mode]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      renderInspectPlots();
    });
  });
  $("pinMemBtn").addEventListener("click", toggleMemoryTrace);
  $("resetZoomBtn").addEventListener("click", () => {
    state.zoomRange = null;
    renderInspectPlots();
  });
  $("clearMarkersBtn").addEventListener("click", () => {
    state.markers = [];
    renderInspectPlots();
  });
  $("smithZoomBtn").addEventListener("click", () => {
    state.smithAutoZoom = !state.smithAutoZoom;
    $("smithZoomBtn").textContent = state.smithAutoZoom ? t("btn_smith_zoom") : t("btn_smith_full");
    renderInspectPlots();
  });
  $("ovlStabBtn").addEventListener("click", () => {
    state.ovlStab = !state.ovlStab;
    $("ovlStabBtn").setAttribute("aria-pressed", String(state.ovlStab));
    renderInspectPlots();
  });
  $("ovlNoiseBtn").addEventListener("click", () => {
    state.ovlNoise = !state.ovlNoise;
    $("ovlNoiseBtn").setAttribute("aria-pressed", String(state.ovlNoise));
    renderInspectPlots();
  });
  $("ovlQBtn").addEventListener("click", () => {
    state.ovlQ = !state.ovlQ;
    $("ovlQBtn").setAttribute("aria-pressed", String(state.ovlQ));
    renderInspectPlots();
  });
  document.querySelectorAll("#benchTabs [data-btab]").forEach((btn) => {
    btn.addEventListener("click", () => switchBenchTab(btn.getAttribute("data-btab")));
  });
  document.querySelectorAll("#checkFilterSeg [data-flt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.checkFilter = btn.getAttribute("data-flt");
      document.querySelectorAll("#checkFilterSeg [data-flt]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      renderInspectChecks();
    });
  });
  $("runLmatchBtn").addEventListener("click", runLMatch);
  $("toContractBtn").addEventListener("click", bridgeInspectToContract);
  $("inspExpHtmlBtn").addEventListener("click", () => exportReport("html"));
  $("inspExpYamlBtn").addEventListener("click", () => exportReport("yaml"));
  $("expHtmlBtn").addEventListener("click", () => exportReport("html"));
  $("expYamlBtn").addEventListener("click", () => exportReport("yaml"));
  $("copyJsonBtn").addEventListener("click", async () => {
    if (!state.report) return;
    const text = JSON.stringify(state.report, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      toast(t("toast_copied"), "ok");
    } catch {
      try {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
        toast(t("toast_copied"), "ok");
      } catch (err) {
        toast(err.message || "Copy failed", "fail");
      }
    }
  });
  $("expSplotSvgBtn").addEventListener("click", () =>
    exportSvgStandalone($("splotHost")?.querySelector("svg"), "rfauto_splot.svg")
  );
  $("expStabSvgBtn").addEventListener("click", () =>
    exportSvgStandalone($("stabGainHost")?.querySelector("svg"), "rfauto_stability.svg")
  );
  $("expLmatchSvgBtn").addEventListener("click", () =>
    exportSvgStandalone($("lmatchSmithHost")?.querySelector("svg"), "rfauto_lmatch.svg")
  );
  $("expTdrSvgBtn").addEventListener("click", () =>
    exportSvgStandalone($("tdrHost")?.querySelector("svg"), "rfauto_tdr.svg")
  );

  // Bounds & Cascade controls
  $("boundSearch").addEventListener("input", renderBoundList);
  document.querySelectorAll("#domSeg [data-dom]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.domain = btn.getAttribute("data-dom");
      document.querySelectorAll("#domSeg [data-dom]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      renderBoundList();
    });
  });
  $("evalBoundBtn").addEventListener("click", evaluateActiveBound);
  $("expParetoSvgBtn").addEventListener("click", () =>
    exportSvgStandalone($("paretoHost")?.querySelector("svg"), "rfauto_pareto.svg")
  );
  $("cascadeAddBtn").addEventListener("click", () => {
    state.cascadeStages.push({
      name: `Stage ${state.cascadeStages.length + 1}`,
      gain_db: 10,
      nf_db: 4,
      iip3_dbm: 15,
    });
    renderCascadeBuilder();
    runCascadeCompute();
  });
  $("cascadeRunBtn").addEventListener("click", runCascadeCompute);
  $("budgetDemoBtn")?.addEventListener("click", () => runLinkBudgetDemo(true));
  $("budgetRunBtn")?.addEventListener("click", () => runLinkBudgetDemo(false));
  $("polyDemoBtn")?.addEventListener("click", () => runFeasibilityDemo(true));
  $("polyRunBtn")?.addEventListener("click", () => runFeasibilityDemo(false));
  document.querySelectorAll("#polySliceSeg [data-pslice]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.feasSlice = btn.getAttribute("data-pslice");
      document.querySelectorAll("#polySliceSeg [data-pslice]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      renderFeasibilityPolytope();
    });
  });

  // Compare controls
  $("runCmpBtn").addEventListener("click", runCompare);
  $("cmpDemo1").addEventListener("click", () => {
    state.cmpBaseUpload = null;
    state.cmpCandUpload = null;
    $("cmpBase").value = "qucs_prj_mline_hammerstad_hammerstad.s2p";
    $("cmpCand").value = "qucs_prj_mline_hammerstad_kirschning.s2p";
    runCompare();
  });
  $("cmpDemo2").addEventListener("click", () => {
    state.cmpBaseUpload = null;
    state.cmpCandUpload = null;
    $("cmpBase").value = "Agilent_E5071B.s4p";
    $("cmpCand").value = "RS_ZNB8.s4p";
    runCompare();
  });
  $("cmpDemo3")?.addEventListener("click", () => {
    state.cmpBaseUpload = null;
    state.cmpCandUpload = null;
    $("cmpBase").value = "physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_primary.s2p";
    $("cmpCand").value = "physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_secondary.s2p";
    runCompare();
  });
  document.querySelectorAll("#cmpPairSeg [data-cpair]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.cmpPair = btn.getAttribute("data-cpair");
      document.querySelectorAll("#cmpPairSeg [data-cpair]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      renderCompareResult();
    });
  });
  $("expCmpSvgBtn").addEventListener("click", () =>
    exportSvgStandalone($("cmpOverlayHost")?.querySelector("svg"), "rfauto_compare.svg")
  );

  // Contract, Batch, Self-Test & Paginated Corpus Explorer
  document.querySelectorAll("#cntTabs [data-ctab]").forEach((btn) => {
    btn.addEventListener("click", () => switchCntTab(btn.getAttribute("data-ctab")));
  });
  $("yamlBadBtn").addEventListener("click", () => {
    $("yamlInput").value = BAD_YAML;
    $("yamlDataset").value = "";
    runYamlVerify();
  });
  $("yamlGoodBtn").addEventListener("click", () => {
    $("yamlInput").value = GOOD_YAML;
    $("yamlDataset").value = "BFU520_05V0_010mA_NF_SP.s2p";
    runYamlVerify();
  });
  $("yamlMaskBtn").addEventListener("click", () => {
    $("yamlInput").value = MASK_YAML;
    $("yamlDataset").value = "data_ring_slot.s2p";
    runYamlVerify();
  });
  $("runVerifyBtn").addEventListener("click", runYamlVerify);
  $("mbAddBtn").addEventListener("click", addMaskRuleToYaml);
  $("batchDemoBtn").addEventListener("click", runBatchDemo);
  $("batchPvt20Btn")?.addEventListener("click", runBatchPvt20);
  document.querySelectorAll("#batchPairSeg [data-bpair]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.batchPair = btn.getAttribute("data-bpair");
      document.querySelectorAll("#batchPairSeg [data-bpair]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      renderBatchResult();
    });
  });
  $("expBatchSvgBtn").addEventListener("click", () =>
    exportSvgStandalone($("batchCloudHost")?.querySelector("svg"), "rfauto_corners.svg")
  );
  $("selfTestBtn").addEventListener("click", runSelfTest);
  bindV5Events();

  // Dataset Explorer facets & pagination
  let qTimer = null;
  $("dsQuery").addEventListener("input", () => {
    clearTimeout(qTimer);
    qTimer = setTimeout(() => {
      state.dsPage = 1;
      fetchDatasetsPage();
    }, 120);
  });
  document.querySelectorAll("#dsOriginRow [data-origin]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dsOrigin = btn.getAttribute("data-origin");
      state.dsPage = 1;
      document.querySelectorAll("#dsOriginRow [data-origin]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      fetchDatasetsPage();
    });
  });
  document.querySelectorAll("#dsBandRow [data-band]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dsBand = btn.getAttribute("data-band");
      state.dsPage = 1;
      document.querySelectorAll("#dsBandRow [data-band]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      fetchDatasetsPage();
    });
  });
  document.querySelectorAll("#dsPortSeg [data-port]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.dsPort = btn.getAttribute("data-port");
      state.dsPage = 1;
      document.querySelectorAll("#dsPortSeg [data-port]").forEach((b) => {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      fetchDatasetsPage();
    });
  });
  $("dsNoiseOnly").addEventListener("change", (e) => {
    state.dsHasNoise = Boolean(e.target.checked);
    state.dsPage = 1;
    fetchDatasetsPage();
  });
  $("dsPrevBtn").addEventListener("click", () => {
    if (state.dsPage > 1) {
      state.dsPage -= 1;
      fetchDatasetsPage();
    }
  });
  $("dsNextBtn").addEventListener("click", () => {
    if (state.dsPage < state.dsTotalPages) {
      state.dsPage += 1;
      fetchDatasetsPage();
    }
  });
}

boot().catch((err) => {
  toast(`Boot error: ${err.message}`, "fail");
});
