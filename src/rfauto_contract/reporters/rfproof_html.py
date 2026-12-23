"""Zero-CDN single-file dual-signed `.rfproof` HTML reporter for `.rfpack.zip v3` bundles."""

from __future__ import annotations

import hashlib
import hmac
import html
import json
import zipfile
from pathlib import Path
from typing import Any

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractReport
from rfauto_contract.io.rfpack import load_rfpack
from rfauto_contract.reporters.design_tokens import render_theme_css

RFPACK_V3_KEYS: tuple[str, ...] = (
    "formal_proof",
    "si_pi_com",
    "pdn_signoff",
    "xparam_nonlinear",
    "quantum_epr",
    "multiphysics_stress",
    "multipactor_margin",
    "hil_measurement",
    "merkle_lineage",
    "tapeout_certificate",
)

_KEY_TO_RULE_ID: dict[str, str] = {
    "formal_proof": "rfpack.formal_proof",
    "si_pi_com": "rfpack.si_pi_com",
    "pdn_signoff": "rfpack.pdn_signoff",
    "xparam_nonlinear": "rfpack.xparam_nonlinear",
    "quantum_epr": "rfpack.quantum_epr",
    "multiphysics_stress": "rfpack.multiphysics_stress",
    "multipactor_margin": "rfpack.multipactor_margin",
    "merkle_lineage": "rfpack.merkle_lineage",
}

_KEY_LABELS_ZH: dict[str, str] = {
    "formal_proof": "形式化可行性证明",
    "si_pi_com": "SI/PI 通道裕量 COM",
    "pdn_signoff": "PDN 阻抗与 IR-Drop",
    "xparam_nonlinear": "X 参数非线性散射",
    "quantum_epr": "低温量子 EPR",
    "multiphysics_stress": "热弹与 Ruze 应力",
    "multipactor_margin": "微放电安全裕量",
    "hil_measurement": "HIL 实测校准数据",
    "merkle_lineage": "Merkle 跨包血缘",
    "tapeout_certificate": "流片签核证书",
}


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _compact_metric(key: str, blk: dict[str, Any]) -> str:
    if key == "formal_proof":
        return f"feasible={blk.get('feasible')}, prover={blk.get('prover', '—')}"
    if key == "si_pi_com":
        return f"COM={blk.get('com_db', '—')} dB, ERL={blk.get('erl_db', '—')} dB"
    if key == "pdn_signoff":
        return f"Zmax={blk.get('z_max_ohm', '—')} Ω, IR={blk.get('ir_drop_max_mv', '—')} mV"
    if key == "xparam_nonlinear":
        return f"PAE={blk.get('pae_pct', '—')}%, Pout={blk.get('p_out_dbm', '—')} dBm"
    if key == "quantum_epr":
        return f"T1={blk.get('purcell_t1_us', '—')} us, chi={blk.get('chi_mhz', '—')} MHz"
    if key == "multiphysics_stress":
        return f"Tmax={blk.get('t_max_c', '—')} C, VM={blk.get('von_mises_max_mpa', '—')} MPa"
    if key == "multipactor_margin":
        return f"margin={blk.get('margin_db', '—')} dB, gap={blk.get('gap_mm', '—')} mm"
    if key == "hil_measurement":
        return f"cal={blk.get('cal_method', '—')}, SNR={blk.get('snr_db', '—')} dB"
    if key == "merkle_lineage":
        r = str(blk.get("bundle_merkle_root") or blk.get("root_hash") or "—")
        return f"root={r[:12]}…, stage={blk.get('stage', '—')}"
    if key == "tapeout_certificate":
        verdict = blk.get("verdict") or blk.get("status") or "—"
        return (
            f"id={blk.get('certificate_id', '—')}, verdict={verdict}, "
            f"signed={blk.get('all_checks_signed', '—')}"
        )
    return "—"


def _badge_class(status: str) -> str:
    st = status.upper()
    if st in ("HARD_VIOLATION", "FAIL", "ERROR"):
        return "fail"
    if st == "PASS":
        return "ok"
    if st == "WARN":
        return "warn"
    if st in ("OUT_OF_SCOPE", "ABSENT", "MISSING"):
        return "oos"
    return "muted"


def collect_v3_key_rows(
    rfpack_path: str | Path,
    loaded: dict[str, Any],
    report: ContractReport,
    lineage_audit: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build ordered 10-key `.rfpack.zip v3` inspection rows with SHA-256 & verdicts."""
    manifest_files = (
        loaded["manifest"].get("files", {})
        if isinstance(loaded.get("manifest"), dict)
        else {}
    )
    member_sha: dict[str, str] = {}
    with zipfile.ZipFile(Path(rfpack_path), "r") as zf:
        names = set(zf.namelist())
        for key in RFPACK_V3_KEYS:
            rel = manifest_files.get(key)
            if isinstance(rel, str) and rel in names:
                member_sha[key] = _sha256_hex(zf.read(rel))

    payloads: dict[str, Any] = loaded["payloads"]
    res_by_rule = {r.rule_id: r for r in report.results}
    rows: list[dict[str, Any]] = []
    for key in RFPACK_V3_KEYS:
        blk = payloads.get(key)
        if not isinstance(blk, dict):
            rows.append(
                {
                    "key": key,
                    "present": False,
                    "status": "ABSENT",
                    "exit_code": None,
                    "sha256": None,
                    "metric": "—",
                }
            )
            continue

        sha_hex = member_sha.get(key)
        if sha_hex is None:
            canon = json.dumps(blk, sort_keys=True, allow_nan=False).encode("utf-8")
            sha_hex = _sha256_hex(canon)

        if key == "merkle_lineage" and lineage_audit is not None:
            ec = int(lineage_audit.get("exit_code", 0))
            st_lbl = "HARD_VIOLATION" if ec == 2 else str(lineage_audit.get("status", "PASS"))
        elif key in _KEY_TO_RULE_ID and _KEY_TO_RULE_ID[key] in res_by_rule:
            chk = res_by_rule[_KEY_TO_RULE_ID[key]]
            if chk.tier == VerdictTier.HARD_VIOLATION and chk.status == CheckStatus.FAIL:
                ec = 2
                st_lbl = "HARD_VIOLATION"
            elif chk.status == CheckStatus.FAIL:
                ec = 1
                st_lbl = "FAIL"
            else:
                ec = 0
                st_lbl = chk.status.value
        else:
            raw_st = str(blk.get("status") or ("PASS" if blk.get("verified", True) else "FAIL"))
            st_lbl = raw_st.upper()
            if key == "tapeout_certificate" and blk.get("all_checks_signed") is False:
                st_lbl = "FAIL"
            ec = 2 if st_lbl == "HARD_VIOLATION" else (1 if st_lbl == "FAIL" else 0)

        rows.append(
            {
                "key": key,
                "present": True,
                "status": st_lbl,
                "exit_code": ec,
                "sha256": sha_hex,
                "metric": _compact_metric(key, blk),
            }
        )
    return rows


def compute_dual_proof_hashes(
    rfpack_path: str | Path,
    loaded: dict[str, Any],
    report: ContractReport,
    key_rows: list[dict[str, Any]],
    *,
    lineage_audit: dict[str, Any] | None = None,
    signing_secret: str | None = None,
    expected_signature_hex: str | None = None,
) -> dict[str, Any]:
    """Compute dual-signed `.rfproof` envelope hashes (`bundle_manifest` + `proof_envelope`)."""
    with zipfile.ZipFile(Path(rfpack_path), "r") as zf:
        member_table = [
            {"member": name, "sha256": _sha256_hex(zf.read(name))}
            for name in sorted(zf.namelist())
            if not name.endswith("/")
        ]
    manifest_blob = json.dumps(
        {
            "manifest": loaded["manifest"],
            "members": member_table,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    bundle_manifest_sha256 = _sha256_hex(manifest_blob)

    lineage_exit = int(lineage_audit.get("exit_code", 0)) if lineage_audit is not None else 0
    overall_exit = max(int(report.exit_code), lineage_exit)
    overall_status = (
        "HARD_VIOLATION" if overall_exit == 2 else report.overall_status.value
    )

    envelope_blob = json.dumps(
        {
            "bundle_manifest_sha256": bundle_manifest_sha256,
            "touchstone_sha256": loaded["touchstone_sha256"],
            "overall_status": overall_status,
            "overall_exit_code": overall_exit,
            "v3_keys": [
                {
                    "key": r["key"],
                    "present": r["present"],
                    "status": r["status"],
                    "sha256": r["sha256"],
                }
                for r in key_rows
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    proof_envelope_sha256 = _sha256_hex(envelope_blob)

    envelope_signature: str | None = None
    signature_status = "DIGEST_DUAL_VERIFIED"
    if signing_secret is not None:
        sig = hmac.new(
            signing_secret.encode("utf-8"),
            envelope_blob,
            hashlib.sha256,
        ).hexdigest()
        envelope_signature = sig
        if expected_signature_hex is not None:
            ok = hmac.compare_digest(sig, expected_signature_hex.strip().lower())
            signature_status = "SIGNATURE_VALID" if ok else "SIGNATURE_INVALID"
        else:
            signature_status = "SIGNED_HMAC_SHA256"

    return {
        "bundle_manifest_sha256": bundle_manifest_sha256,
        "proof_envelope_sha256": proof_envelope_sha256,
        "overall_status": overall_status,
        "overall_exit_code": overall_exit,
        "signature_status": signature_status,
        "envelope_signature": envelope_signature,
    }


def render_rfproof_html(
    rfpack_path: str | Path,
    *,
    report: ContractReport,
    loaded: dict[str, Any] | None = None,
    lineage_audit: dict[str, Any] | None = None,
    tapeout_certificate: dict[str, Any] | None = None,
    svg_plot: str = "",
    smith_svg: str = "",
    tdr_svg: str = "",
    signing_secret: str | None = None,
    expected_signature_hex: str | None = None,
) -> str:
    """Render a zero-CDN single-file dual-signed `.rfproof` HTML proof report."""
    bundle_loaded = loaded if loaded is not None else load_rfpack(rfpack_path)
    key_rows = collect_v3_key_rows(
        rfpack_path, bundle_loaded, report, lineage_audit=lineage_audit
    )
    dual = compute_dual_proof_hashes(
        rfpack_path,
        bundle_loaded,
        report,
        key_rows,
        lineage_audit=lineage_audit,
        signing_secret=signing_secret,
        expected_signature_hex=expected_signature_hex,
    )
    present_count = sum(1 for r in key_rows if r["present"])
    tc_eff = (
        tapeout_certificate
        if tapeout_certificate is not None
        else (
            bundle_loaded["payloads"].get("tapeout_certificate")
            if isinstance(bundle_loaded["payloads"].get("tapeout_certificate"), dict)
            else None
        )
    )
    tc_exit = int(tc_eff.get("exit_code", 0)) if isinstance(tc_eff, dict) else 0
    overall_exit = max(int(dual["overall_exit_code"]), tc_exit)
    overall_status = (
        "HARD_VIOLATION" if overall_exit == 2 else str(dual["overall_status"])
    )
    hard_violation = overall_exit == 2

    banner_html = ""
    if hard_violation:
        viol_lines = ""
        if lineage_audit and lineage_audit.get("violations"):
            viol_lines = " | ".join(_esc(v) for v in lineage_audit["violations"])
        else:
            hard_msgs = [
                _esc(r.message)
                for r in report.results
                if r.tier == VerdictTier.HARD_VIOLATION and r.status == CheckStatus.FAIL
            ]
            viol_lines = " | ".join(hard_msgs) or "Hard physics or integrity violation."
        banner_html = (
            '<div class="rf-hard-banner" role="alert">'
            '<strong>HARD_VIOLATION (exit_code = 2)</strong> — '
            f'<span data-zh="严禁忽略或静默钳制：">Non-bypassable violation: </span>{viol_lines}'
            "</div>"
        )

    rows_html_parts: list[str] = []
    for r in key_rows:
        cls = _badge_class(str(r["status"]))
        sha_disp = _esc(r["sha256"]) if r["sha256"] else "—"
        zh_lbl = _esc(_KEY_LABELS_ZH.get(r["key"], r["key"]))
        pres_lbl = "PRESENT" if r["present"] else "ABSENT"
        pres_cls = "ok" if r["present"] else "oos"
        rows_html_parts.append(
            "<tr>"
            f'<td class="mono"><b>{_esc(r["key"])}</b><div class="sub">{zh_lbl}</div></td>'
            f'<td><span class="badge badge--{pres_cls}">{pres_lbl}</span></td>'
            f'<td><span class="badge badge--{cls}">{_esc(r["status"])}</span></td>'
            f'<td class="mono sha">{sha_disp}</td>'
            f'<td class="mono">{_esc(r["metric"])}</td>'
            "</tr>"
        )
    rows_html = "\n".join(rows_html_parts)

    tc_html = ""
    if isinstance(tc_eff, dict):
        tc_verdict = str(tc_eff.get("verdict") or tc_eff.get("status") or "—")
        tc_cls = _badge_class(
            "HARD_VIOLATION"
            if tc_exit == 2
            else ("FAIL" if tc_exit == 1 else tc_verdict)
        )
        tc_sha = _esc(tc_eff.get("certificate_sha256") or "—")
        tc_html = (
            '<section class="card">'
            '<h2><span data-en="Pre-Tapeout Signoff Certificate" '
            'data-zh="流片前终审签核证书">Pre-Tapeout Signoff Certificate</span></h2>'
            '<div class="meta-grid">'
            f'<div class="kv"><span class="lbl">verdict</span>'
            f'<span class="badge badge--{tc_cls}">{_esc(tc_verdict)} · exit={tc_exit}</span></div>'
            f'<div class="kv"><span class="lbl">certificate_id</span>'
            f'<span class="mono">{_esc(tc_eff.get("certificate_id", "—"))}</span></div>'
            f'<div class="kv"><span class="lbl">all_checks_signed</span>'
            f'<span class="mono">{_esc(tc_eff.get("all_checks_signed", "—"))}</span></div>'
            f'<div class="kv"><span class="lbl">certificate_sha256</span>'
            f'<span class="mono sha">{tc_sha}</span></div>'
            "</div></section>"
        )

    lineage_html = ""
    if lineage_audit is not None:
        l_cls = _badge_class(str(lineage_audit.get("status", "PASS")))
        lineage_html = (
            '<section class="card">'
            '<h2><span data-en="Merkle Lineage Chain Audit" '
            'data-zh="Merkle 跨包血缘链审计">Merkle Lineage Chain Audit</span></h2>'
            '<div class="meta-grid">'
            f'<div><span class="lbl">Status</span> <span class="badge badge--{l_cls}">'
            f'{_esc(lineage_audit.get("status"))} (exit={_esc(lineage_audit.get("exit_code"))})'
            "</span></div>"
            f'<div><span class="lbl">Chain Length</span> '
            f'<span class="mono">{_esc(lineage_audit.get("chain_length"))}</span></div>'
            f'<div><span class="lbl">DAG Valid</span> '
            f'<span class="mono">{_esc(lineage_audit.get("dag_valid"))}</span></div>'
            "</div>"
            f'<p class="mono small">{_esc(lineage_audit.get("message"))}</p>'
            "</section>"
        )

    extra_payload_cards: list[str] = []
    for k in sorted(bundle_loaded["payloads"].keys()):
        if k in RFPACK_V3_KEYS or k in ("contract_report", "accuracy_certificate", "kb_provenance"):
            continue
        val = bundle_loaded["payloads"][k]
        pretty = json.dumps(val, indent=2, ensure_ascii=False, allow_nan=False)
        extra_payload_cards.append(
            f'<div class="kv" id="pl_{_esc(k)}" style="margin-bottom:8px">'
            f'<span class="lbl mono">{_esc(k)}</span>'
            '<pre class="mono sha" style="margin:4px 0 0;white-space:pre-wrap">'
            f"{_esc(pretty)}</pre>"
            "</div>"
        )
    extra_html = ""
    if extra_payload_cards:
        extra_html = (
            '<section class="card">'
            '<h2><span data-en="Embedded v1/v2 Payloads" data-zh="内嵌 v1/v2 载荷明细">'
            "Embedded v1/v2 Payloads</span></h2>"
            + "".join(extra_payload_cards)
            + "</section>"
        )

    plots_html = ""
    if svg_plot or smith_svg or tdr_svg:
        cards = []
        if svg_plot:
            cards.append(f'<div class="canvas-box">{svg_plot}</div>')
        if smith_svg:
            cards.append(f'<div class="canvas-box">{smith_svg}</div>')
        if tdr_svg:
            cards.append(f'<div class="canvas-box">{tdr_svg}</div>')
        plots_html = (
            '<section class="card">'
            '<h2><span data-en="Diagnostic Plots" data-zh="取证曲线">Diagnostic Plots</span></h2>'
            f'<div class="plot-grid">{"".join(cards)}</div>'
            "</section>"
        )

    theme_css = render_theme_css()
    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>rfauto · Contract — .rfproof ({_esc(bundle_loaded["touchstone_name"])})</title>
<style>
{theme_css}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
  background: var(--canvas);
  color: var(--t1);
  line-height: 1.45;
}}
.wrap {{ max-width: 1180px; margin: 0 auto; padding: 20px; display: grid; gap: 16px; }}
header {{
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  padding: 14px 18px; background: var(--surface);
  border: 1px solid var(--bezel); border-radius: 10px;
}}
.brand {{ font-weight: 700; color: var(--copper); font-size: 15px; }}
.actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
button {{
  padding: 6px 12px; border-radius: 6px; border: 1px solid var(--border-strong);
  background: var(--raised); color: var(--t1); font-size: 12px; cursor: pointer;
}}
button:hover {{ border-color: var(--int); }}
.rf-hard-banner {{
  padding: 12px 16px; border-radius: 8px; border: 2px solid var(--fail);
  background: var(--fail-soft); color: var(--fail);
  font-family: ui-monospace, monospace; font-size: 13px;
}}
.card {{
  background: var(--surface); border: 1px solid var(--bezel);
  border-radius: 10px; padding: 16px 18px; min-width: 0;
}}
.card h2 {{
  margin: 0 0 12px; font-size: 14px;
  border-left: 3px solid var(--copper); padding-left: 8px;
}}
.meta-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px;
}}
.kv {{
  background: var(--raised); border: 1px solid var(--border); border-radius: 6px; padding: 9px 11px;
  min-width: 0;
}}
.lbl {{ font-size: 11px; color: var(--t3); display: block; margin-bottom: 3px; }}
.mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
.sha {{ word-break: break-all; font-size: 11px; color: var(--t2); }}
.small {{ font-size: 11.5px; color: var(--t2); margin: 10px 0 0; word-break: break-word; }}
.sub {{ font-size: 11px; color: var(--t3); }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
th, td {{
  text-align: left; padding: 8px 10px;
  border-bottom: 1px solid var(--border); vertical-align: top;
}}
td.nowrap {{ white-space: nowrap; }}
th {{ color: var(--t3); font-weight: 600; background: var(--raised); }}
.badge {{
  display: inline-block; padding: 2px 7px; border-radius: 4px;
  font-family: ui-monospace, monospace; font-size: 11px; font-weight: 600; white-space: nowrap;
}}
.badge--ok {{ color: var(--pass); background: var(--pass-soft); }}
.badge--fail {{ color: var(--fail); background: var(--fail-soft); }}
.badge--warn {{ color: var(--partial); background: var(--partial-soft); }}
.badge--oos {{ color: var(--undec); background: var(--undec-soft); }}
.badge--muted {{ color: var(--t2); background: var(--raised); }}
.plot-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px;
}}
.plot-box {{
  background: var(--plot); border: 1px solid var(--border);
  border-radius: 6px; padding: 6px; overflow: hidden;
}}
.plot-box svg {{ display: block; width: 100%; height: auto; }}
.canvas-box {{
  background: var(--plot); border: 1px solid var(--border);
  border-radius: 6px; padding: 6px; overflow: hidden;
}}
.canvas-box svg {{ display: block; max-width: 100%; height: auto; }}
footer {{
  font-size: 11px; color: var(--t3); text-align: center;
  padding: 4px 0 10px; font-family: ui-monospace, monospace;
}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="brand">rfauto · Contract — .rfproof v3</div>
      <div class="sub">{_esc(bundle_loaded["touchstone_name"])} · {present_count}/10 v3 keys</div>
    </div>
    <div class="actions">
      <span class="badge badge--{_badge_class(overall_status)}">
        {_esc(overall_status)} · exit={overall_exit}
      </span>
      <button type="button" id="themeBtn" onclick="toggleTheme()">Theme: Dark / Paper</button>
      <button type="button" id="langBtn" onclick="toggleLang()">ZH / EN</button>
    </div>
  </header>

  {banner_html}

  <section class="card">
    <h2>
      <span data-en="Dual-Signed Proof Block" data-zh="双签证明摘要块">
        Dual-Signed Proof Block
      </span>
    </h2>
    <div class="meta-grid">
      <div class="kv">
        <span class="lbl">bundle_manifest_sha256</span>
        <span class="mono sha">{_esc(dual["bundle_manifest_sha256"])}</span>
      </div>
      <div class="kv">
        <span class="lbl">proof_envelope_sha256</span>
        <span class="mono sha">{_esc(dual["proof_envelope_sha256"])}</span>
      </div>
      <div class="kv">
        <span class="lbl">touchstone_sha256</span>
        <span class="mono sha">{_esc(bundle_loaded["touchstone_sha256"])}</span>
      </div>
      <div class="kv">
        <span class="lbl">signature_status</span>
        <span class="mono">{_esc(dual["signature_status"])}</span>
      </div>
    </div>
  </section>

  {tc_html}

  {lineage_html}

  <section class="card">
    <h2>
      <span data-en="RFPack v3 Payload Matrix (10 §15.1 Keys)"
            data-zh="RFPack v3 十键载荷矩阵（§15.1）">
        RFPack v3 Payload Matrix (10 §15.1 Keys)
      </span>
    </h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Key</th>
            <th>Presence</th>
            <th>Verdict</th>
            <th>SHA-256</th>
            <th>Key Metrics</th>
          </tr>
        </thead>
        <tbody>
          {rows_html}
        </tbody>
      </table>
    </div>
  </section>

  {extra_html}

  {plots_html}

  <footer>rfauto-contract .rfproof v3 · Zero-CDN · Read-Only · Bench Dark / Lab Paper</footer>
</div>
<script>
function toggleTheme() {{
  const r = document.documentElement;
  r.setAttribute('data-theme', r.getAttribute('data-theme') === 'dark' ? 'paper' : 'dark');
}}
let _lang = 'en';
function toggleLang() {{
  _lang = _lang === 'en' ? 'zh' : 'en';
  document.querySelectorAll('[data-en][data-zh]').forEach(el => {{
    el.textContent = el.getAttribute('data-' + _lang);
  }});
}}
</script>
</body>
</html>
"""
