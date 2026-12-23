/* rfauto · Contract v2.0.0 — Shared Workbench State, Presets & Helpers */

export const BAD_YAML =
  'schema_version: "0.1"\nname: "Ideal 3-Port Check"\n' +
  "device: {passive: true, reciprocal: true, num_ports: 3}\n" +
  "bounds:\n  lossless_reciprocal_3port:\n" +
  "    lossless_ideal: true\n    all_ports_matched: true\n";

export const GOOD_YAML =
  'schema_version: "0.1"\nname: "BFU520 Noise Check"\n' +
  "device: {passive: false, reciprocal: false, num_ports: 2}\n" +
  "specs:\n" +
  '  - {id: nfmin, metric: nfmin_db, band: ["600 MHz", "1800 MHz"], op: "<=", limit: "1.5 dB"}\n' +
  "forensics: {check_passivity: false, check_reciprocity: false, " +
  "check_causality: false, check_undersampling: false}\n";

export const MASK_YAML =
  'schema_version: "0.1"\nname: "Ring Slot W-Band Return Loss"\n' +
  "device: {passive: true, reciprocal: true, num_ports: 2}\n" +
  "specs:\n" +
  '  - {id: s11_band, metric: s_db, port_out: 1, port_in: 1, band: ["83 GHz", "90 GHz"], op: "<=", limit: "-10 dB"}\n' +
  "forensics: {check_passivity: true, check_reciprocity: true, check_causality: false, check_undersampling: false}\n";

export const BATCH_DEMO_CORNERS = [
  "qucs_prj_mline_hammerstad_hammerstad.s2p",
  "qucs_prj_mline_hammerstad_kirschning.s2p",
  "qucs_prj_mline_hammerstad_kobayashi.s2p",
  "qucs_prj_mline_hammerstad_yamashita.s2p",
  "qucs_prj_mline_schneider_schneider.s2p",
  "qucs_prj_mline_wheeler_schneider.s2p",
];

export const BATCH_DEMO_YAML =
  'schema_version: "0.1"\nname: "Microstrip 6-Model Corner Yield"\n' +
  "device: {passive: true, reciprocal: true, num_ports: 2}\n" +
  "corners:\n  min_yield: 0.8\n" +
  "specs:\n" +
  '  - {id: s21_il, metric: s_db, port_out: 2, port_in: 1, band: ["1 GHz", "18 GHz"], op: ">=", limit: "-1.35 dB"}\n' +
  '  - {id: s11_rl, metric: s_db, port_out: 1, port_in: 1, band: ["1 GHz", "18 GHz"], op: "<=", limit: "-15 dB"}\n' +
  "forensics: {check_passivity: true, check_reciprocity: true, check_causality: false, check_undersampling: false}\n";

export const BATCH_PVT20_YAML =
  'schema_version: "0.1"\nname: "5G n77 Bandpass Filter (20 PVT Corners)"\n' +
  "device: {passive: true, reciprocal: true, num_ports: 2}\n" +
  "corners:\n  min_yield: 0.75\n" +
  "specs:\n" +
  '  - {id: s21_pass, metric: s_db, port_out: 2, port_in: 1, band: ["3.55 GHz", "3.85 GHz"], op: ">=", limit: "-3.0 dB"}\n' +
  '  - {id: s11_match, metric: s_db, port_out: 1, port_in: 1, band: ["3.55 GHz", "3.85 GHz"], op: "<=", limit: "-10 dB"}\n' +
  "forensics: {check_passivity: true, check_reciprocity: true, check_causality: false, check_undersampling: false}\n";

export const state = {
  lang: "zh",
  theme: "dark",
  ws: "home",
  inspCollapsed: true,
  bundle: {
    i18n: {},
    checkLabels: {},
    rcaLabels: {},
    glossary: [],
    ruleLabels: {},
    ruleForms: {},
  },
  catalog: null,
  showcase: [],
  activeDemoIdx: 0,
  // Dataset Explorer (paginated multi-facet over 2,581+ files)
  datasetsPage: [],
  dsTotalAvailable: 2581,
  dsMatched: 0,
  dsPage: 1,
  dsPageSize: 40,
  dsTotalPages: 1,
  categories: {},
  dsCornerFamilies: {},
  dsCat: "",
  dsPort: "",
  dsOrigin: "",
  dsBand: "",
  dsHasNoise: false,
  // Inspect
  origin: "vna_measurement",
  inspectPayload: null,
  inspectName: "",
  charts: null,
  report: null,
  mode: "mag_db",
  splitPanes: true,
  hiddenTraces: new Set(),
  zoomRange: null,
  cursorIdx: null,
  markers: [],
  memoryTrace: null,
  smithAutoZoom: true,
  smithProbe: null,
  smatrixPair: "S11",
  ovlStab: false,
  ovlNoise: false,
  ovlQ: false,
  checkFilter: "ALL",
  benchTab: "checks",
  lmatchResp: null,
  lmatchSolIdx: 0,
  // Bounds & Cascade Builder
  domain: "all",
  activeBoundKey: "power_handling_breakdown",
  boundResp: null,
  paretoResp: null,
  cascadeStages: [
    { name: "LNA", gain_db: 18, nf_db: 1.1, iip3_dbm: 4 },
    { name: "Mixer", gain_db: -6, nf_db: 7.5, iip3_dbm: 12 },
    { name: "IF Amp", gain_db: 22, nf_db: 3.5, iip3_dbm: 16 },
  ],
  cascadeResp: null,
  budgetResp: null,
  feasResp: null,
  feasSlice: "fbw_vs_rl",
  // Compare
  cmpBaseUpload: null,
  cmpCandUpload: null,
  cmpResp: null,
  cmpPair: "S21",
  // Contract, Batch, RFPack & Self-Test
  cntTab: "single",
  yamlResp: null,
  batchResp: null,
  batchPair: "S21",
  rfpackResp: null,
  selfTestResp: null,
  // Loop Bench v5.x Signoff
  v5SipiResp: null,
  v5MpResp: null,
  v5MpField: "temperature_c",
  v5RpV3Resp: null,
  v5RpV3ActiveKey: null,
  // Palette search
  paletteOpen: false,
  searchMatches: [],
  searchCursor: -1,
};

export const $ = (id) => document.getElementById(id);

export const esc = (v) =>
  String(v ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

export function t(key) {
  const entry = state.bundle.i18n[key];
  if (!entry) return key;
  return entry[state.lang] || entry.zh || key;
}

export function checkLabel(ruleId) {
  const entry = state.bundle.checkLabels[ruleId];
  return entry ? entry[state.lang] || entry.zh : ruleId;
}

export function stCls(s) {
  const u = String(s || "").toUpperCase();
  if (u === "PASS") return "ok";
  if (u === "FAIL" || u === "ERROR") return "err";
  if (u === "WARN") return "warn";
  if (u === "OUT_OF_SCOPE") return "oos";
  return "muted";
}

export function stTxt(s) {
  const u = String(s || "").toUpperCase();
  if (u === "PASS") return t("st_pass");
  if (u === "FAIL" || u === "ERROR") return t("st_fail");
  if (u === "WARN") return t("st_warn");
  if (u === "OUT_OF_SCOPE") return t("st_oos");
  return t("st_idle");
}

export function fmtNum(v) {
  if (v == null || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  if (Math.abs(n) >= 1000) return n.toFixed(1);
  if (Math.abs(n) >= 10) return n.toFixed(2);
  return n.toFixed(3);
}

let _toastTimer = null;
export function toast(msg, tone = "") {
  const el = $("toast");
  if (!el) return;
  const norm = tone === "fail" ? "err" : tone;
  el.textContent = msg;
  el.className = `nx-toast is-show${norm ? ` is-${norm}` : ""}`;
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => el.classList.remove("is-show"), 2400);
}

export function readUploadedFile(file, cb) {
  const reader = new FileReader();
  reader.onload = () => cb(String(reader.result || ""));
  reader.readAsText(file);
}

export function wireDropzone(el, input, onFile, multi = false) {
  if (!el) return;
  if (input) {
    el.addEventListener("click", (e) => {
      if (e.target !== input) input.click();
    });
    input.addEventListener("change", () => {
      if (input.files && input.files.length) {
        onFile(multi ? Array.from(input.files) : input.files[0]);
      }
      input.value = "";
    });
  }
  ["dragenter", "dragover"].forEach((ev) =>
    el.addEventListener(ev, (e) => {
      e.preventDefault();
      el.classList.add("is-drag");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    el.addEventListener(ev, (e) => {
      e.preventDefault();
      el.classList.remove("is-drag");
    })
  );
  el.addEventListener("drop", (e) => {
    const files = e.dataTransfer?.files;
    if (files && files.length) {
      onFile(multi ? Array.from(files) : files[0]);
    }
  });
}

export function localizeRca(cause) {
  const map = state.bundle.rcaLabels[cause.code];
  if (map) {
    return {
      summary: state.lang === "zh" ? map.summary_zh : map.summary_en,
      actions: state.lang === "zh" ? map.actions_zh : map.actions_en,
    };
  }
  return {
    summary: cause.summary || cause.code,
    actions: cause.next_actions || cause.actions || [],
  };
}

export function localizeCheckMsg(r) {
  if (state.lang !== "zh") return r.message || "";
  const id = r.rule_id || "";
  const st = String(r.status || "").toUpperCase();
  const f = r.worst_freq_hz ? `（最差频点 ${(r.worst_freq_hz / 1e9).toFixed(3)} GHz）` : "";
  if (id === "checks.forensics.integrity") {
    return st === "PASS" ? "频率单调递增，S 参数矩阵无 NaN/Inf。" : "存在异常或非有限数值，请检查源数据。";
  }
  if (id === "checks.forensics.passivity") {
    const sv = r.measured != null ? `最大奇异值 σmax = ${Number(r.measured).toFixed(4)}` : "";
    return st === "PASS"
      ? `${sv}，满足无源能量守恒。`
      : st === "OUT_OF_SCOPE"
        ? "已标记为有源器件，自动跳过无源性判定。"
        : `${sv} 超过上限${f}。`;
  }
  if (id === "checks.forensics.reciprocity") {
    const d = r.measured != null ? `max|S-S^T| = ${Number(r.measured).toFixed(4)}` : "";
    return st === "PASS"
      ? `${d}，满足 Lorentz 互易性。`
      : st === "OUT_OF_SCOPE"
        ? "已声明非互易器件（如放大器/隔离器），自动跳过。"
        : `${d} 超出容差${f}。`;
  }
  if (id === "checks.causality") {
    return st === "PASS"
      ? "滤波色散因果性核验通过。"
      : st === "OUT_OF_SCOPE"
        ? "扫频带宽过窄或缺少必要前提，诚实返回「暂不适用」。"
        : `检测到疑似非因果色散残差${f}。`;
  }
  if (id === "checks.undersampling") {
    return st === "PASS" ? "采样密度充足，未检出隐蔽高 Q 谐振峰。" : `建议加密扫频步长${f}。`;
  }
  if (id === "checks.tdr") {
    const det = r.details || {};
    return det.z_min_ohm != null
      ? `TDR 阻抗范围 ${Number(det.z_min_ohm).toFixed(1)}–${Number(det.z_max_ohm).toFixed(1)} Ω（参考 50 Ω）。`
      : "TDR 阶跃阻抗已计算。";
  }
  return r.message || "";
}
