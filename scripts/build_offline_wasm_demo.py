"""Pure-Python stdlib builder for the zero-CDN <3 MB offline WebAssembly 1.0 health-check bundle.

Emits:
  - docs/web-demo/rfcontract_core.wasm  (standalone WebAssembly 1.0 f64 kernel, zero imports)
  - docs/web-demo/index.html            (self-contained single-file offline demo, base64 WASM)
  - docs/web-demo/README.md             (offline usage & rebuild instructions)

Supports `--check` to verify deterministic byte-identical artifacts and total size < 3 MB.
"""

from __future__ import annotations

import argparse
import base64
import math
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "web-demo"
MAX_BUNDLE_BYTES = 3 * 1024 * 1024  # 3 MB hard cap

_WASM_MAGIC = b"\x00asm\x01\x00\x00\x00"
_F64 = 0x7C
_OP_LOCAL_GET = 0x20
_OP_LOCAL_SET = 0x21
_OP_F64_CONST = 0x44
_OP_F64_SQRT = 0x9F
_OP_F64_ADD = 0xA0
_OP_F64_SUB = 0xA1
_OP_F64_MUL = 0xA2
_OP_F64_DIV = 0xA3
_OP_F64_MIN = 0xA4
_OP_F64_MAX = 0xA5
_OP_END = 0x0B


def _uleb128(val: int) -> bytes:
    assert val >= 0
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _vec(items: list[bytes]) -> bytes:
    return _uleb128(len(items)) + b"".join(items)


def _section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + _uleb128(len(payload)) + payload


def _f64_const(val: float) -> bytes:
    return bytes([_OP_F64_CONST]) + struct.pack("<d", float(val))


def _lget(idx: int) -> bytes:
    return bytes([_OP_LOCAL_GET]) + _uleb128(idx)


def _lset(idx: int) -> bytes:
    return bytes([_OP_LOCAL_SET]) + _uleb128(idx)


def _func_type(n_params: int, n_results: int = 1) -> bytes:
    return b"\x60" + _vec([bytes([_F64])] * n_params) + _vec([bytes([_F64])] * n_results)


def _func_body(n_f64_locals: int, code: bytes) -> bytes:
    locals_vec = _vec([_uleb128(n_f64_locals) + bytes([_F64])]) if n_f64_locals else b"\x00"
    body = locals_vec + code + bytes([_OP_END])
    return _uleb128(len(body)) + body


def _export_func(name: str, func_idx: int) -> bytes:
    nb = name.encode("utf-8")
    return _uleb128(len(nb)) + nb + b"\x00" + _uleb128(func_idx)


def build_wasm_bytes() -> bytes:
    """Emit standalone WebAssembly 1.0 module with exact f64 RF physical-check kernels."""
    f_mag_sq = _func_body(
        0,
        _lget(0) + _lget(0) + bytes([_OP_F64_MUL])
        + _lget(1) + _lget(1) + bytes([_OP_F64_MUL])
        + bytes([_OP_F64_ADD]),
    )
    f_recip = _func_body(
        2,
        _lget(0) + _lget(2) + bytes([_OP_F64_SUB]) + _lset(4)
        + _lget(1) + _lget(3) + bytes([_OP_F64_SUB]) + _lset(5)
        + _f64_const(2.0)
        + _lget(4) + _lget(4) + bytes([_OP_F64_MUL])
        + _lget(5) + _lget(5) + bytes([_OP_F64_MUL])
        + bytes([_OP_F64_ADD, _OP_F64_MUL, _OP_F64_SQRT]),
    )
    f_sigma = _func_body(
        5,
        _lget(0) + _lget(0) + bytes([_OP_F64_MUL])
        + _lget(1) + _lget(1) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lget(2) + _lget(2) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lget(3) + _lget(3) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lget(4) + _lget(4) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lget(5) + _lget(5) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lget(6) + _lget(6) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lget(7) + _lget(7) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lset(8)
        + _lget(0) + _lget(6) + bytes([_OP_F64_MUL])
        + _lget(1) + _lget(7) + bytes([_OP_F64_MUL, _OP_F64_SUB])
        + _lget(2) + _lget(4) + bytes([_OP_F64_MUL])
        + _lget(3) + _lget(5) + bytes([_OP_F64_MUL, _OP_F64_SUB, _OP_F64_SUB])
        + _lset(9)
        + _lget(0) + _lget(7) + bytes([_OP_F64_MUL])
        + _lget(1) + _lget(6) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lget(2) + _lget(5) + bytes([_OP_F64_MUL])
        + _lget(3) + _lget(4) + bytes([_OP_F64_MUL, _OP_F64_ADD, _OP_F64_SUB])
        + _lset(10)
        + _lget(9) + _lget(9) + bytes([_OP_F64_MUL])
        + _lget(10) + _lget(10) + bytes([_OP_F64_MUL, _OP_F64_ADD])
        + _lset(11)
        + _lget(8) + _lget(8) + bytes([_OP_F64_MUL])
        + _f64_const(4.0) + _lget(11) + bytes([_OP_F64_MUL, _OP_F64_SUB])
        + _f64_const(0.0) + bytes([_OP_F64_MAX])
        + _lset(12)
        + _f64_const(0.5)
        + _lget(8) + _lget(12) + bytes([_OP_F64_SQRT, _OP_F64_ADD, _OP_F64_MUL, _OP_F64_SQRT]),
    )
    f_chu = _func_body(
        1,
        _f64_const(1.0) + _lget(0) + bytes([_OP_F64_DIV]) + _lset(1)
        + _lget(1) + _lget(1) + bytes([_OP_F64_MUL])
        + _lget(1) + bytes([_OP_F64_MUL])
        + _lget(1) + bytes([_OP_F64_ADD]),
    )
    f_bf_code = bytearray()
    f_bf_code += _f64_const(-math.pi)
    f_bf_code += _lget(0) + _lget(1) + bytes([_OP_F64_MUL, _OP_F64_DIV])
    f_bf_code += _f64_const(-60.0) + bytes([_OP_F64_MAX])
    f_bf_code += _f64_const(0.0) + bytes([_OP_F64_MIN])
    f_bf_code += _f64_const(128.0) + bytes([_OP_F64_DIV])
    f_bf_code += _lset(2)
    f_bf_code += _f64_const(1.0 / math.factorial(8))
    for k in range(7, -1, -1):
        f_bf_code += _lget(2) + bytes([_OP_F64_MUL])
        f_bf_code += _f64_const(1.0 / math.factorial(k)) + bytes([_OP_F64_ADD])
    f_bf_code += _lset(3)
    for _ in range(7):
        f_bf_code += _lget(3) + _lget(3) + bytes([_OP_F64_MUL]) + _lset(3)
    f_bf_code += _lget(3)
    f_bf = _func_body(2, bytes(f_bf_code))
    f_margin = _func_body(
        0,
        _f64_const(1.0) + _lget(1) + bytes([_OP_F64_ADD])
        + _lget(0) + bytes([_OP_F64_SUB]),
    )
    types_sec = _section(
        1,
        _vec([_func_type(2), _func_type(4), _func_type(8), _func_type(1)]),
    )
    funcs_sec = _section(
        3,
        _vec([_uleb128(i) for i in (0, 1, 2, 3, 0, 0)]),
    )
    exports_sec = _section(
        7,
        _vec([
            _export_func("mag_sq", 0),
            _export_func("reciprocity_err_2x2", 1),
            _export_func("sigma_max_2x2", 2),
            _export_func("chu_q_limit", 3),
            _export_func("bode_fano_rl_limit", 4),
            _export_func("passivity_margin", 5),
        ]),
    )
    code_sec = _section(10, _vec([f_mag_sq, f_recip, f_sigma, f_chu, f_bf, f_margin]))
    return _WASM_MAGIC + types_sec + funcs_sec + exports_sec + code_sec


def build_offline_html(wasm_b64: str) -> str:
    """Build self-contained zero-CDN single-file offline WebAssembly demo HTML."""
    csp = (
        "default-src 'none'; "
        "script-src 'unsafe-inline' 'wasm-unsafe-eval'; "
        "style-src 'unsafe-inline'"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{csp}">
<title>rfauto-contract v2.0.0 — Offline WASM Health Check</title>
<style>
:root {{
  --canvas:#0B0F16; --surface:#121822; --raised:#18202D; --border:#273244;
  --t1:#E6EDF6; --t2:#B6C2D4; --t3:#8897AD; --copper:#F0A868;
  --int:#4D9DFF; --pass:#3DD68C; --fail:#FF6B7A; --warn:#F5B841;
}}
html[data-theme="light"] {{
  --canvas:#F5F7FA; --surface:#FFFFFF; --raised:#EEF2F6; --border:#CFD7E2;
  --t1:#111827; --t2:#374151; --t3:#4B5563; --copper:#A55B18;
  --int:#1D5FD6; --pass:#0D7A47; --fail:#B91C2B; --warn:#92600A;
}}
*{{box-sizing:border-box}}
body{{
  margin:0; font-family:system-ui,-apple-system,sans-serif;
  background:var(--canvas); color:var(--t1); line-height:1.5;
}}
header{{
  display:flex; align-items:center; justify-content:space-between;
  padding:12px 20px; border-bottom:1px solid var(--border); background:var(--surface);
}}
.brand{{font-weight:700; letter-spacing:.01em; color:var(--copper)}}
.btn{{
  border:1px solid var(--border); background:var(--raised); color:var(--t1);
  padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px;
}}
.btn:hover{{border-color:var(--int)}}
main{{max-width:920px; margin:24px auto; padding:0 16px; display:grid; gap:16px}}
.card{{
  background:var(--surface); border:1px solid var(--border);
  border-radius:8px; padding:16px;
}}
.drop{{
  border:2px dashed var(--border); border-radius:8px;
  padding:24px; text-align:center; color:var(--t2); cursor:pointer;
}}
.drop:hover{{border-color:var(--copper)}}
.grid{{
  display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
  gap:10px; margin-top:12px;
}}
.kpi{{
  background:var(--raised); border:1px solid var(--border);
  border-radius:6px; padding:10px 12px;
}}
.kpi b{{display:block; font-size:18px; font-variant-numeric:tabular-nums}}
.pass{{color:var(--pass)}} .fail{{color:var(--fail)}} .warn{{color:var(--warn)}}
.tip{{
  display:inline-flex; align-items:center; justify-content:center;
  width:16px; height:16px; border-radius:50%; border:1px solid var(--border);
  font-size:11px; color:var(--t3); margin-left:4px; cursor:help;
}}
.mono{{font-family:ui-monospace,Consolas,monospace; font-size:12px; color:var(--t2)}}
footer{{
  max-width:920px; margin:8px auto 24px; padding:0 16px;
  color:var(--t3); font-size:12px; display:flex; justify-content:space-between;
}}
</style>
</head>
<body>
<header>
  <div>
    <span class="brand">rfauto · Contract v2.0.0</span>
    <span class="mono" data-i18n="sub">离线 WASM 体检台</span>
  </div>
  <div style="display:flex;gap:8px">
    <button class="btn" id="demoBtn" data-i18n="demo">载入合成样例</button>
    <button class="btn" id="langBtn">EN</button>
    <button class="btn" id="themeBtn" data-i18n="theme">Lab Paper</button>
  </div>
</header>
<main>
  <section class="card">
    <div class="drop" id="dropZone">
      <div data-i18n="drop">拖放本地 .s1p/.s2p 文件或点击选择（零上传）</div>
      <input type="file" id="fileInput" accept=".s1p,.s2p,.ts" hidden>
    </div>
    <div class="grid" id="kpiGrid">
      <div class="kpi">
        <span data-i18n="k_sig">最大奇异值 σmax</span>
        <span class="tip" title="sigma_max(S) <= 1 for passive networks.">?</span>
        <b id="vSigma">—</b>
      </div>
      <div class="kpi">
        <span data-i18n="k_rec">互易误差 ||S-Sᵀ||F</span>
        <span class="tip" title="Frobenius reciprocity residual |S12-S21|. ">?</span>
        <b id="vRecip">—</b>
      </div>
      <div class="kpi">
        <span data-i18n="k_pas">无源状态</span>
        <b id="vStatus">—</b>
      </div>
      <div class="kpi">
        <span data-i18n="k_bf">Bode-Fano 下界</span>
        <span class="tip" title="Exact exp(-pi / (RC * BW)) bound.">?</span>
        <b id="vBf">—</b>
      </div>
    </div>
  </section>
  <section class="card">
    <div class="mono" id="summaryLog" data-i18n="ready">WASM 1.0 内核加载中…</div>
  </section>
</main>
<footer>
  <span>rfauto-contract v2.0.0 · Bench Dark / Lab Paper</span>
  <span data-i18n="foot">零 CDN · 零上传 · 纯 WebAssembly 1.0</span>
</footer>
<script>
const WASM_B64 = "{wasm_b64}";
const I18N = {{
  zh: {{
    sub: "离线 WASM 体检台",
    demo: "载入合成样例",
    theme: "Lab Paper",
    drop: "拖放本地 .s1p/.s2p 文件或点击选择（零上传）",
    k_sig: "最大奇异值 σmax",
    k_rec: "互易误差 ||S-Sᵀ||F",
    k_pas: "无源状态",
    k_bf: "Bode-Fano 下界",
    ready: "WASM 1.0 内核就绪（零外部依赖）",
    foot: "零 CDN · 零上传 · 纯 WebAssembly 1.0"
  }},
  en: {{
    sub: "Offline WASM Health Check",
    demo: "Load Synthetic Sample",
    theme: "Bench Dark",
    drop: "Drop local .s1p/.s2p Touchstone file or click to browse",
    k_sig: "Max Singular Value σmax",
    k_rec: "Reciprocity ||S-Sᵀ||F",
    k_pas: "Passivity Verdict",
    k_bf: "Bode-Fano Bound",
    ready: "WASM 1.0 kernel ready (zero external deps)",
    foot: "Zero-CDN · Local-Only · Pure WebAssembly 1.0"
  }}
}};
let lang = "zh", wasmExports = null;
function applyLang() {{
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-i18n]").forEach(el => {{
    const k = el.getAttribute("data-i18n");
    if (I18N[lang][k]) el.textContent = I18N[lang][k];
  }});
  document.getElementById("langBtn").textContent = lang === "zh" ? "EN" : "中文";
}}
function decodeB64(b64) {{
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return u;
}}
function toRI(a, b, fmt) {{
  if (fmt === "RI") return [a, b];
  const r = b * Math.PI / 180;
  const m = fmt === "DB" ? Math.pow(10, a / 20) : a;
  return [m * Math.cos(r), m * Math.sin(r)];
}}
function auditText(text, label) {{
  if (!wasmExports) return;
  let fmt = "MA", maxSig = 0, maxRec = 0, nPts = 0;
  for (const raw of text.split(/\\r?\\n/)) {{
    const line = raw.split("!")[0].trim();
    if (!line) continue;
    if (line.startsWith("#")) {{
      const up = line.toUpperCase();
      fmt = up.includes("RI") ? "RI" : (up.includes("DB") ? "DB" : "MA");
      continue;
    }}
    const nums = line.split(/\\s+/).map(Number);
    if (nums.some(x => !Number.isFinite(x))) continue;
    if (nums.length >= 9) {{
      const [s11r,s11i] = toRI(nums[1], nums[2], fmt);
      const [s21r,s21i] = toRI(nums[3], nums[4], fmt);
      const [s12r,s12i] = toRI(nums[5], nums[6], fmt);
      const [s22r,s22i] = toRI(nums[7], nums[8], fmt);
      const sig = wasmExports.sigma_max_2x2(s11r,s11i,s12r,s12i,s21r,s21i,s22r,s22i);
      const rec = wasmExports.reciprocity_err_2x2(s12r,s12i,s21r,s21i);
      if (sig > maxSig) maxSig = sig;
      if (rec > maxRec) maxRec = rec;
      nPts++;
    }} else if (nums.length >= 3) {{
      const [s11r,s11i] = toRI(nums[1], nums[2], fmt);
      const sig = Math.sqrt(wasmExports.mag_sq(s11r, s11i));
      if (sig > maxSig) maxSig = sig;
      nPts++;
    }}
  }}
  const margin = wasmExports.passivity_margin(maxSig, 1e-3);
  const bf = wasmExports.bode_fano_rl_limit(1e-10, 2 * Math.PI * 1e9);
  const bfDb = (20 * Math.log10(Math.max(bf, 1e-12))).toFixed(2);
  document.getElementById("vSigma").textContent = maxSig.toFixed(6);
  document.getElementById("vRecip").textContent = maxRec.toExponential(2);
  const st = document.getElementById("vStatus");
  st.textContent = margin >= 0 ? "PASS" : "HARD_VIOLATION (exit 2)";
  st.className = margin >= 0 ? "pass" : "fail";
  document.getElementById("vBf").textContent = bfDb + " dB";
  const chu = wasmExports.chu_q_limit(0.5).toFixed(2);
  document.getElementById("summaryLog").textContent =
    `${{label}}: ${{nPts}} pts | σmax=${{maxSig.toFixed(6)}} | Chu(ka=0.5)=${{chu}}`;
}}
WebAssembly.instantiate(decodeB64(WASM_B64), {{}}).then(({{instance}}) => {{
  wasmExports = instance.exports;
  applyLang();
}});
document.getElementById("langBtn").addEventListener("click", () => {{
  lang = lang === "zh" ? "en" : "zh";
  applyLang();
}});
document.getElementById("themeBtn").addEventListener("click", () => {{
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
}});
const DEMO_S2P = [
  "# GHz S RI R 50",
  "2.0 0.08 0.01 0.88 -0.10 0.88 -0.10 0.08 0.01",
  "3.0 0.06 0.02 0.86 -0.12 0.86 -0.12 0.06 0.02",
].join("\\n");
document.getElementById("demoBtn").addEventListener("click", () => {{
  auditText(DEMO_S2P, "synthetic_bpf.s2p");
}});
const dz = document.getElementById("dropZone");
const fi = document.getElementById("fileInput");
dz.addEventListener("click", () => fi.click());
dz.addEventListener("dragover", e => e.preventDefault());
dz.addEventListener("drop", async e => {{
  e.preventDefault();
  const f = e.dataTransfer.files[0];
  if (f) auditText(await f.text(), f.name);
}});
fi.addEventListener("change", async () => {{
  const f = fi.files[0];
  if (f) auditText(await f.text(), f.name);
}});
</script>
</body>
</html>
"""


def build_readme(wasm_bytes_len: int, html_bytes_len: int) -> str:
    return (
        "# Offline WebAssembly Health-Check Demo (`rfauto-contract v2.0.0`)\n\n"
        "- Zero external CDN URLs, zero Pyodide, works offline via `file://` or static HTTP.\n"
        "- GitHub Pages is NOT enabled by default (local offline preview only).\n"
        f"- Artifacts: `rfcontract_core.wasm` ({wasm_bytes_len} bytes), "
        f"`index.html` ({html_bytes_len} bytes).\n"
        "- Rebuild deterministically: `python scripts/build_offline_wasm_demo.py`\n"
        "- Verify artifacts & size budget (< 3 MB): "
        "`python scripts/build_offline_wasm_demo.py --check`\n"
        "- Run Node.js numerical parity test: "
        "`node --test tests/js/test_offline_wasm_demo.mjs`\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build offline zero-CDN WASM demo bundle.")
    parser.add_argument("--check", action="store_true", help="Verify determinism & < 3 MB cap.")
    args = parser.parse_args(argv)

    wasm_bytes = build_wasm_bytes()
    wasm_b64 = base64.b64encode(wasm_bytes).decode("ascii")
    html_text = build_offline_html(wasm_b64)
    readme_text = build_readme(len(wasm_bytes), len(html_text.encode("utf-8")))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wasm_path = OUT_DIR / "rfcontract_core.wasm"
    html_path = OUT_DIR / "index.html"
    readme_path = OUT_DIR / "README.md"

    if args.check:
        ok = (
            wasm_path.is_file()
            and html_path.is_file()
            and readme_path.is_file()
            and wasm_path.read_bytes() == wasm_bytes
            and html_path.read_bytes() == html_text.encode("utf-8")
            and readme_path.read_bytes() == readme_text.encode("utf-8")
        )
        total = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file())
        if not ok:
            print("FAIL: offline WASM demo artifacts out of date.", file=sys.stderr)
            return 1
        if total >= MAX_BUNDLE_BYTES:
            print(f"FAIL: bundle size {total} >= {MAX_BUNDLE_BYTES}.", file=sys.stderr)
            return 1
        print(f"OK: offline WASM demo verified (wasm={len(wasm_bytes)} B, total={total} B < 3 MB).")
        return 0

    wasm_path.write_bytes(wasm_bytes)
    html_path.write_bytes(html_text.encode("utf-8"))
    readme_path.write_bytes(readme_text.encode("utf-8"))
    total = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file())
    print(
        f"Built docs/web-demo: wasm={len(wasm_bytes)} B, html={len(html_text)} B, total={total} B"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
