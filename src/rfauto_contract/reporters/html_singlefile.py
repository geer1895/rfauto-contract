"""Zero-CDN bilingual (zh/en) offline HTML report sharing rfauto family design tokens."""

from __future__ import annotations

import hashlib
import html
import json
from typing import Any

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractReport, ContractSpec, NetworkData
from rfauto_contract.reporters.charts import (
    extract_interactive_chart_data,
    render_mask_svg,
    render_smith_svg,
    render_tdr_svg,
)
from rfauto_contract.reporters.design_tokens import chart_palettes_json, render_theme_css

__all__ = [
    "SingleFileHtmlReporter",
    "render_mask_svg",
    "render_smith_svg",
    "render_tdr_svg",
]

_STATUS_CLASS: dict[CheckStatus, str] = {
    CheckStatus.PASS: "pass",
    CheckStatus.FAIL: "fail",
    CheckStatus.WARN: "warn",
    CheckStatus.OUT_OF_SCOPE: "oos",
    CheckStatus.SKIPPED: "muted",
    CheckStatus.ERROR: "fail",
}


class SingleFileHtmlReporter:
    """Render ContractReport as a self-contained bilingual offline HTML engineering report."""

    format_name = "html"

    def render(
        self,
        report: ContractReport,
        *,
        svg_plot: str | None = None,
        smith_svg: str | None = None,
        tdr_svg: str | None = None,
        nominal: NetworkData | None = None,
        spec: ContractSpec | None = None,
        touchstone_sha256: str | None = None,
        touchstone_name: str | None = None,
        accuracy_certificate: dict[str, Any] | None = None,
        kb_notes: list[dict[str, Any]] | None = None,
        extra_payloads: dict[str, Any] | None = None,
    ) -> str:
        from rfauto_contract import __version__

        esc = html.escape
        badge_cls = _STATUS_CLASS.get(report.overall_status, "muted")
        theme_css = render_theme_css(brace_escape=False)
        pal_json = chart_palettes_json()

        eff_sha = touchstone_sha256 or (
            str(report.metadata["touchstone_sha256"])
            if report.metadata.get("touchstone_sha256")
            else None
        )
        eff_ts_name = touchstone_name
        if nominal is not None and nominal.source_path is not None:
            if eff_ts_name is None:
                eff_ts_name = nominal.source_path.name
            if eff_sha is None and nominal.source_path.is_file():
                eff_sha = hashlib.sha256(nominal.source_path.read_bytes()).hexdigest()

        eff_cert = accuracy_certificate
        if eff_cert is None and isinstance(report.metadata.get("accuracy_certificate"), dict):
            eff_cert = report.metadata["accuracy_certificate"]

        eff_kb = kb_notes
        if eff_kb is None and isinstance(report.metadata.get("kb_notes"), list):
            eff_kb = report.metadata["kb_notes"]

        eff_extra = extra_payloads
        if eff_extra is None and isinstance(report.metadata.get("rfpack_payloads"), dict):
            eff_extra = report.metadata["rfpack_payloads"]

        n_total = len(report.results)
        n_pass = sum(1 for r in report.results if r.status == CheckStatus.PASS)
        n_fail = sum(1 for r in report.results if r.status in (CheckStatus.FAIL, CheckStatus.ERROR))
        n_warn = sum(1 for r in report.results if r.status == CheckStatus.WARN)
        pass_rate = f"{(n_pass / n_total * 100):.0f}%" if n_total else "N/A"
        corner_str = (
            f"{report.corner_yield * 100:.1f}%" if report.corner_yield is not None else "N/A"
        )
        margin_str = (
            f"{report.worst_spec_margin:+.3f}" if report.worst_spec_margin is not None else "N/A"
        )
        reward_str = (
            f"{report.rlvr_reward.total_reward:+.3f}" if report.rlvr_reward is not None else "N/A"
        )

        cpk_str = ""
        for res_item in report.results:
            if res_item.rule_id == "checks.corners.yield":
                cpk = res_item.details.get("cpk")
                lcb = res_item.details.get("yield_lcb_95")
                parts: list[str] = []
                if lcb is not None:
                    parts.append(f"LCB95={float(lcb) * 100:.0f}%")
                if cpk is not None:
                    parts.append(f"Cpk={float(cpk):.2f}")
                if parts:
                    cpk_str = f' <small class="substat">({" / ".join(parts)})</small>'

        rows_html: list[str] = []
        for r in report.results:
            rcls = _STATUS_CLASS.get(r.status, "muted")
            measured = f"{r.measured:.4g} {esc(r.units)}".strip() if r.measured is not None else "-"
            limit = f"{r.limit:.4g} {esc(r.units)}".strip() if r.limit is not None else "-"
            margin = f"{r.margin:+.4g}" if r.margin is not None else "-"
            freq = f"{r.worst_freq_hz / 1e9:.4g} GHz" if r.worst_freq_hz is not None else "-"

            bar_svg = ""
            if r.margin is not None:
                norm = max(-1.0, min(1.0, r.margin / 6.0))
                width_px = int(abs(norm) * 48)
                x_pos = 50 if norm >= 0 else 50 - width_px
                bar_col = "var(--pass)" if norm >= 0 else "var(--fail)"
                bar_svg = (
                    '<svg width="104" height="12" viewBox="0 0 104 12" aria-label="margin bar">'
                    '<rect x="2" y="4" width="100" height="4" rx="2" fill="var(--border)"/>'
                    '<line x1="52" y1="1" x2="52" y2="11" stroke="var(--t3)" stroke-width="1"/>'
                    f'<rect x="{x_pos + 2}" y="2" width="{max(width_px, 2)}" height="8" '
                    f'rx="2" fill="{bar_col}"/></svg>'
                )

            details_parts: list[str] = [esc(r.message)]
            if r.assumptions_checked:
                assump = ", ".join(esc(a) for a in r.assumptions_checked)
                details_parts.append(
                    f"<details><summary>Assumptions ({len(r.assumptions_checked)})</summary>"
                    f"<small>{assump}</small></details>"
                )
            if r.remediation_hint:
                details_parts.append(
                    f'<div class="hint"><strong>Hint:</strong> {esc(r.remediation_hint)}</div>'
                )
            if r.interpretation:
                details_parts.append(
                    f'<div class="interp"><em>{esc(r.interpretation)}</em></div>'
                )
            if r.provenance:
                details_parts.append(f'<div class="prov">Ref: {esc(r.provenance)}</div>')

            rows_html.append(
                f'<tr data-status="{esc(r.status.value)}" data-rule="{esc(r.rule_id.lower())}">'
                f"<td class='nowrap'><code>{esc(r.rule_id)}</code></td>"
                f"<td class='nowrap'><code>{esc(r.tier.value)}</code></td>"
                f'<td class="nowrap"><span class="pill {rcls}">{esc(r.status.value)}</span></td>'
                f'<td class="num">{measured}</td>'
                f'<td class="num">{limit}</td>'
                f'<td class="num">{margin}<br>{bar_svg}</td>'
                f'<td class="num">{freq}</td>'
                f"<td>{''.join(details_parts)}</td>"
                "</tr>"
            )

        # Signed offline .rfproof verification receipt card (always embedded).
        by_rule = {r.rule_id: r.status.value for r in report.results}
        axiom_items = []
        for label, i18n_key, tip_key, rid in (
            ("Integrity", "ax_int", "tip_int", "checks.forensics.integrity"),
            ("Passivity", "ax_pas", "tip_pas", "checks.forensics.passivity"),
            ("Reciprocity", "ax_rec", "tip_rec", "checks.forensics.reciprocity"),
            ("Causality", "ax_cau", "tip_cau", "checks.causality"),
        ):
            st_val = by_rule.get(rid, "N/A")
            axiom_items.append(
                f'<span class="ax-item"><strong data-i18n="{i18n_key}">{label}</strong>'
                f'<span class="tip" data-i18n-title="{tip_key}">?</span>: '
                f"<code>{esc(st_val)}</code></span>"
            )
        sha_line = (
            f"<code>{esc(eff_sha)}</code>"
            if eff_sha
            else '<code class="substat" data-i18n="sha_na">N/A (in-memory or bounds-only)</code>'
        )
        csha_line = (
            f"<code>{esc(report.contract_sha256)}</code>"
            if report.contract_sha256
            else '<code class="substat">N/A</code>'
        )
        ts_lbl = f" ({esc(eff_ts_name)})" if eff_ts_name else ""
        axiom_badge_key = "ax_clean" if report.forensics_clean else "ax_flagged"
        proof_card = (
            '<div class="card"><div class="card-head">'
            '<h2><span data-i18n="proof_t">离线验证凭据 (.rfproof)</span>'
            ' <span class="tip" data-i18n-title="tip_proof">?</span></h2>'
            f'<span class="pill {"pass" if report.forensics_clean else "fail"}" '
            f'data-i18n="{axiom_badge_key}">'
            f"{esc('AXIOMS_CLEAN' if report.forensics_clean else 'AXIOMS_FLAGGED')}</span>"
            '</div><div class="card-body">'
            '<div class="prov"><strong data-i18n="ts_sha_lbl">Touchstone SHA-256</strong>'
            f'<span class="tip" data-i18n-title="tip_sha">?</span>{ts_lbl}: {sha_line}</div>'
            '<div class="prov"><strong data-i18n="ct_sha_lbl">Contract SHA-256</strong>'
            f": {csha_line}</div>"
            '<div class="ax-row">'
            f'{"".join(axiom_items)}</div></div></div>'
        )

        cert_card = ""
        if eff_cert:
            cert_rows_list: list[str] = []
            for k, v in eff_cert.items():
                val_str = (
                    json.dumps(v, ensure_ascii=False, allow_nan=False)
                    if isinstance(v, (dict, list))
                    else str(v)
                )
                cert_rows_list.append(
                    f"<tr><td class='cert-k'><code>{esc(str(k))}</code></td>"
                    f"<td class='cert-v'><code>{esc(val_str)}</code></td></tr>"
                )
            cert_rows = "".join(cert_rows_list)
            cert_card = (
                '<div class="card"><div class="card-head">'
                '<h2><span data-i18n="cert_t">求解器精度证书</span>'
                ' <span class="tip" data-i18n-title="tip_cert">?</span></h2>'
                f'<span class="pill pass">schema {esc(str(eff_cert.get("schema_version", "N/A")))}'
                '</span></div><div class="card-body table-scroll">'
                f"<table class='cert-tbl'><tbody>{cert_rows}</tbody></table></div></div>"
            )

        kb_card = ""
        if eff_kb:
            kb_items_list: list[str] = []
            for n in eff_kb:
                kb_title = str(n.get("title") or n.get("rule_id") or "Historical note")
                kb_body = str(n.get("summary") or n.get("note") or "")
                kb_items_list.append(
                    '<div class="rc info">'
                    f"<strong>{esc(kb_title)}</strong>"
                    f'<div class="prov">{esc(kb_body)}</div></div>'
                )
            kb_items = "".join(kb_items_list)
            kb_card = (
                '<div class="card"><div class="card-head">'
                f'<h2><span data-i18n="kb_t">历史失效备忘</span> ({len(eff_kb)})</h2>'
                f'</div><div class="card-body">{kb_items}</div></div>'
            )

        payload_meta: dict[str, tuple[str, str, str]] = {
            "mesh_quality": ("网格质量", "pl_mesh_quality", "tip_pl_mesh"),
            "geometry_spec": ("几何规格", "pl_geometry_spec", "tip_pl_geom"),
            "gradients": ("伴随灵敏度梯度", "pl_gradients", "tip_pl_grad"),
            "corner_manifest": ("工艺角清单", "pl_corner_manifest", "tip_pl_corner"),
            "contract_mask": ("频段约束掩模", "pl_contract_mask", "tip_pl_mask"),
            "solver_hints": ("求解器建议", "pl_solver_hints", "tip_pl_hints"),
            "farfield": ("远场辐射指标", "pl_farfield", "tip_pl_ff"),
            "budget_context": ("链路预算上下文", "pl_budget_context", "tip_pl_budget"),
            "thermal_drift": ("电热频漂", "pl_thermal_drift", "tip_pl_thermal"),
            "calibration_profile": ("材料校准档案", "pl_calibration_profile", "tip_pl_cal"),
            "causal_receipt": ("因果修复回执", "pl_causal_receipt", "tip_pl_causal"),
            "poynting_audit": ("坡印廷能量审计", "pl_poynting_audit", "tip_pl_poynting"),
            "hb_receipt": ("谐波平衡回执", "pl_hb_receipt", "tip_pl_hb"),
            "load_pull_receipt": ("Load-Pull 回执", "pl_load_pull_receipt", "tip_pl_lp"),
            "layout_ports": ("版图端口映射", "pl_layout_ports", "tip_pl_ports"),
        }
        payload_cards_list: list[str] = []
        if eff_extra:
            for pkey in sorted(eff_extra.keys()):
                pval = eff_extra[pkey]
                if pval is None:
                    continue
                zh_title, i18n_k, tip_k = payload_meta.get(
                    pkey, (pkey, "", "tip_pl_generic")
                )
                title_html = (
                    f'<span data-i18n="{i18n_k}">{esc(zh_title)}</span>'
                    if i18n_k
                    else esc(pkey)
                )
                if isinstance(pval, dict):
                    schema_badge = (
                        f'<span class="pill pass">schema '
                        f'{esc(str(pval.get("schema_version")))}</span>'
                        if pval.get("schema_version") is not None
                        else f'<span class="pill">{esc(pkey)}</span>'
                    )
                    p_rows = "".join(
                        f"<tr><td class='cert-k'><code>{esc(str(k))}</code></td>"
                        "<td class='cert-v'><code>"
                        + esc(
                            json.dumps(v, ensure_ascii=False, allow_nan=False)
                            if isinstance(v, (dict, list))
                            else str(v)
                        )
                        + "</code></td></tr>"
                        for k, v in pval.items()
                    )
                    body_html = f"<table class='cert-tbl'><tbody>{p_rows}</tbody></table>"
                else:
                    schema_badge = f'<span class="pill">{esc(pkey)}</span>'
                    body_html = (
                        "<pre class='prov'>"
                        f"{esc(json.dumps(pval, indent=2, ensure_ascii=False, allow_nan=False))}"
                        "</pre>"
                    )
                payload_cards_list.append(
                    '<div class="card"><div class="card-head">'
                    f'<h2>{title_html} <span class="tip" data-i18n-title="{tip_k}">?</span></h2>'
                    f"{schema_badge}</div><div class='card-body table-scroll'>{body_html}</div>"
                    "</div>"
                )
        payload_cards = "".join(payload_cards_list)

        rcs = report.metadata.get("root_causes") or []
        rc_card = ""
        if rcs:
            rc_items = "".join(
                f'<div class="rc {esc(str(c.get("severity", "warn")))}">'
                f'<strong>{esc(str(c.get("summary", "")))}</strong>'
                f'<div class="prov">{esc(" · ".join(str(a) for a in c.get("next_actions", [])))}'
                "</div></div>"
                for c in rcs
            )
            rc_card = (
                '<div class="card"><div class="card-head">'
                f'<h2><span data-i18n="rca">问题定位与排查建议</span> ({len(rcs)})</h2>'
                f'</div><div class="card-body">{rc_items}</div></div>'
            )

        chart_json_str = "null"
        interactive_card = ""
        if nominal is not None:
            chart_data = extract_interactive_chart_data(nominal, spec)
            chart_json_str = json.dumps(chart_data, allow_nan=False).replace("</", "<\\/")
            pair_opts = "".join(
                f'<option value="{esc(p)}">{esc(p)}</option>'
                for p in chart_data.get("pair_names", ["S11"])
            )
            interactive_card = (
                '<div class="card"><div class="card-head">'
                '<h2 data-i18n="plots">交互曲线</h2>'
                '<div class="chart-toolbar">'
                '<label><input type="checkbox" id="togS11" checked> S11</label>'
                '<label><input type="checkbox" id="togS21" checked> S21</label>'
                f'<select id="pairPick">{pair_opts}</select>'
                '</div></div><div class="card-body">'
                '<div id="hoverReadout" class="readout" data-i18n="ro_hint">'
                "悬停查看数值；拖拽频响图放大，双击还原</div>"
                '<div class="plots-grid">'
                '<div class="canvas-box"><div class="ctitle" data-i18n="bode_t">'
                "幅频曲线 (dB)</div>"
                '<canvas id="cvBode" width="540" height="235"></canvas></div>'
                '<div class="canvas-box"><div class="ctitle" data-i18n="smith_t">'
                "Smith 圆图 (VSWR=2)</div>"
                '<canvas id="cvSmith" width="245" height="235"></canvas></div></div>'
                '<div class="canvas-box" style="margin-top:12px">'
                '<div class="ctitle" data-i18n="tdr_t">时域阶跃阻抗 Z(t) · 50 Ω</div>'
                '<canvas id="cvTdr" width="800" height="175"></canvas></div></div></div>'
            )

        static_charts: list[str] = []
        if svg_plot:
            static_charts.append(f'<div class="canvas-box">{svg_plot}</div>')
        if smith_svg:
            static_charts.append(f'<div class="canvas-box">{smith_svg}</div>')
        if tdr_svg:
            static_charts.append(f'<div class="canvas-box">{tdr_svg}</div>')
        static_card = (
            '<div class="card"><div class="card-head"><h2 data-i18n="static_t">矢量图</h2></div>'
            f'<div class="card-body plots-grid">{"".join(static_charts)}</div></div>'
            if static_charts
            else ""
        )

        body = _REPORT_TEMPLATE.format(
            theme_css=theme_css,
            title=esc(report.contract_name),
            badge_cls=badge_cls,
            overall=esc(report.overall_status.value),
            pass_rate=pass_rate,
            n_fail=n_fail,
            n_warn=n_warn,
            n_pass=n_pass,
            n_total=n_total,
            margin_str=margin_str,
            corner_str=corner_str,
            cpk_str=cpk_str,
            reward_str=reward_str,
            forensics="CLEAN" if report.forensics_clean else "FLAGGED",
            proof_card=proof_card,
            cert_card=cert_card,
            kb_card=kb_card,
            payload_cards=payload_cards,
            rc_card=rc_card,
            interactive_card=interactive_card,
            static_card=static_card,
            rows="".join(rows_html),
            exit_code=report.exit_code,
            engine_version=esc(__version__),
            chart_json=chart_json_str,
            pal_json=pal_json,
        )
        return body


_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rfauto-contract — {title}</title>
<style>
{theme_css}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 20px; color: var(--t1); background-color: var(--canvas);
    font-family: "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei UI", system-ui, sans-serif;
  }}
  .wrap {{ max-width: 1260px; margin: 0 auto; display: grid; gap: 14px; min-width: 0; }}
  .kicker {{
    font-size: 11.5px; color: var(--copper); font-weight: 600;
    display: inline-flex; gap: 8px; align-items: center;
  }}
  .kicker::before {{ content: ""; width: 14px; height: 2px; background: var(--copper-dim); }}
  .card {{
    background: var(--surface); border: 1px solid var(--bezel); border-radius: 8px;
    min-width: 0; overflow: hidden;
  }}
  .card-head {{
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 16px; border-bottom: 1px solid var(--border); flex-wrap: wrap;
    background: var(--surface);
    border-radius: 8px 8px 0 0; min-width: 0;
  }}
  .card-head h1 {{
    margin: 0; font-size: 18px; display: flex; gap: 10px; align-items: center;
    flex-wrap: wrap; min-width: 0; overflow-wrap: anywhere;
  }}
  .card-head h2 {{
    margin: 0; font-size: 14px; display: inline-flex; align-items: center; gap: 8px;
    flex-wrap: wrap;
  }}
  .card-head h2::before {{
    content: ""; width: 3px; height: 13px; border-radius: 99px; background: var(--copper-dim);
  }}
  .card-body {{ padding: 14px 16px; min-width: 0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }}
  .tile {{
    background: var(--raised); border: 1px solid var(--border); border-radius: 6px;
    padding: 9px 12px; min-width: 0; overflow: hidden;
  }}
  .tile .lbl {{ font-size: 11px; color: var(--t3); }}
  .tile .val {{
    font-family: ui-monospace, Consolas, monospace; font-size: 16px; font-weight: 700;
    font-feature-settings: "tnum" 1, "zero" 1; margin-top: 2px; overflow-wrap: anywhere;
  }}
  .substat {{ font-size: 10.5px; color: var(--t3); font-weight: 500; }}
  .pill {{
    font-size: 11px; font-weight: 700; padding: 2px 9px; border-radius: 999px;
    border: 1px solid var(--border-strong); background: var(--canvas); color: var(--t2);
    white-space: nowrap;
  }}
  .pill.pass {{ background: var(--pass-soft); border-color: var(--pass-line); color: var(--pass); }}
  .pill.fail {{ background: var(--fail-soft); border-color: var(--fail-line); color: var(--fail); }}
  .pill.warn {{
    background: var(--partial-soft); border-color: var(--partial-line); color: var(--partial);
  }}
  .pill.oos {{
    background: var(--undec-soft); border-color: var(--undec-line); color: var(--undec);
  }}
  .btn, .fbtn {{
    font-size: 12px; cursor: pointer; padding: 5px 10px; border-radius: 5px;
    border: 1px solid var(--border-strong); background: var(--raised); color: var(--t1);
  }}
  .fbtn.active {{ background: var(--int); border-color: var(--int); color: var(--int-ink); }}
  .toolbar, .chart-toolbar {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  }}
  .search, select {{
    padding: 5px 9px; border-radius: 5px; border: 1px solid var(--border-strong);
    background: var(--raised); color: var(--t1); font-size: 12px;
  }}
  .plots-grid {{
    display: grid; grid-template-columns: minmax(0, 1.8fr) minmax(0, 1fr); gap: 12px;
  }}
  .canvas-box {{
    background: var(--raised); border: 1px solid var(--border); border-radius: 6px; padding: 8px;
    min-width: 0;
  }}
  .canvas-box svg {{ display: block; max-width: 100%; height: auto; border-radius: 4px; }}
  .ctitle {{ font-size: 11px; color: var(--t3); margin-bottom: 4px; }}
  canvas {{
    width: 100%; height: auto; display: block; background: var(--plot);
    border: 1px solid var(--border); border-radius: 4px; cursor: crosshair;
  }}
  .readout {{
    font-family: ui-monospace, Consolas, monospace; font-size: 11.5px; color: var(--int);
    background: var(--int-soft); border: 1px solid var(--int-line);
    border-radius: 5px; padding: 6px 10px; margin-bottom: 10px;
    font-feature-settings: "tnum" 1, "zero" 1;
  }}
  .table-scroll {{ overflow-x: auto; max-width: 100%; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; table-layout: auto; }}
  th, td {{
    border-bottom: 1px solid var(--border); padding: 8px 9px; text-align: left;
    vertical-align: top; overflow-wrap: break-word; word-break: normal;
  }}
  td.nowrap {{ white-space: nowrap; }}
  td.nowrap code {{ white-space: nowrap; word-break: normal; }}
  th {{ font-size: 11px; color: var(--t3); background: var(--raised); white-space: nowrap; }}
  td.num {{
    font-family: ui-monospace, Consolas, monospace; white-space: nowrap;
    font-feature-settings: "tnum" 1, "zero" 1; word-break: normal; overflow-wrap: normal;
  }}
  table.cert-tbl {{ table-layout: fixed; }}
  td.cert-k {{ width: 220px; max-width: 35%; font-weight: 600; }}
  td.cert-v {{ overflow-wrap: anywhere; word-break: break-word; }}
  td.cert-v code {{ overflow-wrap: anywhere; word-break: break-all; white-space: normal; }}
  .prov code {{ overflow-wrap: anywhere; word-break: break-all; }}
  .ax-row {{
    display: flex; flex-wrap: wrap; gap: 14px; margin-top: 8px; font-size: 12px;
    align-items: center;
  }}
  .ax-item {{ display: inline-flex; align-items: center; gap: 4px; }}
  .tip {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 14px; height: 14px; border-radius: 999px;
    border: 1px solid var(--border-strong); color: var(--t3);
    font-size: 9.5px; font-weight: 700; cursor: help; user-select: none;
    vertical-align: middle;
  }}
  .tip:hover {{ border-color: var(--int); color: var(--int); }}
  .hint {{ color: var(--copper); font-size: 11.5px; margin-top: 3px; }}
  .interp {{ color: var(--int); font-size: 11.5px; margin-top: 2px; }}
  .prov {{ color: var(--t3); font-size: 11px; margin-top: 2px; }}
  .rc {{
    border-left: 3px solid var(--partial); background: var(--raised);
    border-top: 1px solid var(--border); border-right: 1px solid var(--border);
    border-bottom: 1px solid var(--border); padding: 7px 10px; margin-top: 6px;
    border-radius: 0 5px 5px 0; font-size: 12px;
  }}
  .rc.high {{ border-left-color: var(--fail); }}
  .rc.info {{ border-left-color: var(--undec); }}
  footer.title-block {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    background: var(--surface); border: 1px solid var(--bezel); border-radius: 8px;
    overflow: hidden;
  }}
  footer.title-block .cell {{
    padding: 9px 14px; border-right: 1px solid var(--border); font-size: 11.5px; color: var(--t2);
  }}
  footer.title-block .lbl {{ display: block; font-size: 10px; color: var(--t3); }}
  @media (max-width: 900px) {{ .plots-grid {{ grid-template-columns: minmax(0, 1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="kicker" data-i18n="kicker">rfauto · Contract · 离线检验报告 · 零外网依赖</div>
  <div class="card">
    <div class="card-head">
      <h1>{title} <span class="pill {badge_cls}">{overall}</span></h1>
      <div class="toolbar">
        <button class="btn" id="langBtn" onclick="toggleLang()">EN</button>
        <button class="btn" id="themeBtn" onclick="toggleTheme()">Bench Dark</button>
      </div>
    </div>
    <div class="card-body">
      <div class="kpis">
        <div class="tile"><div class="lbl" data-i18n="kpi_pass">通过率</div>
          <div class="val">{pass_rate}</div></div>
        <div class="tile"><div class="lbl" data-i18n="kpi_fw">失败 / 提醒</div>
          <div class="val">{n_fail} / {n_warn}</div></div>
        <div class="tile"><div class="lbl" data-i18n="kpi_m">最差裕度</div>
          <div class="val">{margin_str}</div></div>
        <div class="tile"><div class="lbl" data-i18n="kpi_c">工艺角良率</div>
          <div class="val">{corner_str}{cpk_str}</div></div>
        <div class="tile"><div class="lbl" data-i18n="kpi_r">综合评分</div>
          <div class="val">{reward_str}</div></div>
        <div class="tile"><div class="lbl" data-i18n="kpi_f">物理底线</div>
          <div class="val">{forensics}</div></div>
      </div>
    </div>
  </div>
  {proof_card}
  {cert_card}
  {kb_card}
  {payload_cards}
  {rc_card}
  {interactive_card}
  {static_card}
  <div class="card">
    <div class="card-head">
      <h2><span data-i18n="tbl_t">逐项检验明细</span> ({n_total})</h2>
      <div class="toolbar">
        <button class="fbtn active" onclick="filterRows('ALL', this)">All ({n_total})</button>
        <button class="fbtn" onclick="filterRows('FAIL', this)">FAIL ({n_fail})</button>
        <button class="fbtn" onclick="filterRows('WARN', this)">WARN ({n_warn})</button>
        <button class="fbtn" onclick="filterRows('OUT_OF_SCOPE', this)">
          OOS <span class="tip" data-i18n-title="tip_oos">?</span>
        </button>
        <button class="fbtn" onclick="filterRows('PASS', this)">PASS ({n_pass})</button>
        <input class="search" id="ruleSearch" placeholder="Search..." oninput="applyFilters()">
      </div>
    </div>
    <div class="card-body table-scroll">
      <table>
        <thead><tr>
          <th data-i18n="th_rule">检验项</th><th data-i18n="th_tier">层级</th>
          <th data-i18n="th_status">结论</th><th data-i18n="th_meas">实测</th>
          <th data-i18n="th_limit">限值</th><th data-i18n="th_margin">裕度</th>
          <th data-i18n="th_freq">最差频点</th><th data-i18n="th_detail">说明</th>
        </tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
  </div>
  <footer class="title-block">
    <div class="cell"><span class="lbl" data-i18n="foot_fam">所属家族</span>rfauto · Contract</div>
    <div class="cell"><span class="lbl" data-i18n="foot_eng">核心引擎</span>
      rfauto-contract v{engine_version}</div>
    <div class="cell"><span class="lbl" data-i18n="foot_exit">退出码</span>{exit_code}</div>
    <div class="cell"><span class="lbl" data-i18n="foot_guar">设计原则</span>
      Zero-Solver · Zero-CDN</div>
  </footer>
</div>
<script>
const SKINS = ['dark', 'paper'];
const PALS = {pal_json};
const LANGS = {{
  zh: {{ kicker: 'rfauto · Contract · 离线检验报告 · 零外网依赖', kpi_pass: '通过率',
    kpi_fw: '失败 / 提醒', kpi_m: '最差裕度', kpi_c: '工艺角良率', kpi_r: '综合评分',
    kpi_f: '物理底线', tbl_t: '逐项检验明细', rca: '问题定位与排查建议', plots: '交互曲线',
    proof_t: '离线验证凭据 (.rfproof)', cert_t: '求解器精度证书', kb_t: '历史失效备忘',
    ax_clean: '公理校验通过', ax_flagged: '公理校验告警',
    ax_int: '完整性', ax_pas: '无源性', ax_rec: '互易性', ax_cau: '因果性',
    ts_sha_lbl: 'Touchstone SHA-256 指纹', ct_sha_lbl: '契约 SHA-256 指纹',
    sha_na: 'N/A（内存对象或仅预审模式）',
    tip_proof: '.rfproof 凭据将文件指纹、契约指纹与物理公理结果'
      + '封存进离线报告，便于复核。',
    tip_sha: 'SHA-256 是文件内容数字指纹，变动即变，用于核对原始数据。',
    tip_cert: '求解器精度证书记录来源求解器、残差或误差估计元数据，本报告原样只读透传。',
    tip_int: '完整性：检查频率是否严格递增、是否存在 NaN/Inf 或损坏条目。',
    tip_pas: '无源性：不供电的器件不能凭空产生能量（最大奇异值 σmax ≤ 1）。',
    tip_rec: '互易性：常规无源对称介质网络满足 S = S^T（隔离器/环形器/放大器除外）。',
    tip_cau: '因果性：系统响应不能早于激励出现；扫频过窄时诚实标为暂不适用。',
    tip_oos: '暂不适用（OUT_OF_SCOPE）：缺少物理前提或频宽不足时主动弃权，不制造假失败。',
    pl_mesh_quality: '网格质量', pl_geometry_spec: '几何规格',
    pl_gradients: '伴随灵敏度梯度', pl_corner_manifest: '工艺角清单',
    pl_contract_mask: '频段约束掩模', pl_solver_hints: '求解器建议',
    pl_farfield: '远场辐射指标', pl_budget_context: '链路预算上下文',
    pl_thermal_drift: '电热频漂', pl_calibration_profile: '材料校准档案',
    pl_causal_receipt: '因果修复回执',
    tip_pl_mesh: '记录四面体网格单元数、畸变/反转单元数与质量统计（只读透传）。',
    tip_pl_geom: '记录几何结构参数与端口尺寸规格，便于跨求解器复核。',
    tip_pl_grad: '求解器导出的目标函数对几何参数的伴随灵敏度梯度。',
    tip_pl_corner: 'PVT 工艺角清单及各角点相对路径与参数扰动定义。',
    tip_pl_mask: '面向下游电磁扫频的频段约束掩模与权重。',
    tip_pl_hints: '历史验证或求解器给出的参考求解提示（只读）。',
    tip_pl_ff: '远场方向性、辐射效率及 E/H 面方向图切片摘要。',
    tip_pl_budget: '该器件在系统级联链路预算中的分配指标与灵敏度上下文。',
    tip_pl_thermal: '功率损耗引起的温升频漂与冷态预畸变数据。',
    tip_pl_cal: '实测拟合的衬底介电常数、损耗角正切与刻蚀偏置校准参数。',
    tip_pl_causal: '由失效症状、参数调整及验证前后裕度构成的因果回执。',
    tip_pl_generic: '封装在 .rfpack.zip 中的附加 JSON 元数据载荷（只读透传）。',
    ro_hint: '悬停查看数值；拖拽频响图放大，双击还原', bode_t: '幅频曲线 (dB)',
    smith_t: 'Smith 圆图 (VSWR=2)', tdr_t: '时域阶跃阻抗 Z(t) · 50 Ω', static_t: '矢量图',
    th_rule: '检验项', th_tier: '层级', th_status: '结论', th_meas: '实测',
    th_limit: '限值', th_margin: '裕度', th_freq: '最差频点', th_detail: '说明',
    foot_fam: '所属家族', foot_eng: '核心引擎', foot_exit: '退出码', foot_guar: '设计原则',
    btn_lang: 'EN' }},
  en: {{ kicker: 'rfauto · Contract · Offline Verification Report · Zero-CDN',
    kpi_pass: 'Pass Rate', kpi_fw: 'Fail / Warn', kpi_m: 'Worst Margin',
    kpi_c: 'Corner Yield', kpi_r: 'Score', kpi_f: 'Physics Floor', tbl_t: 'Check Results',
    rca: 'Diagnostics & Next Steps', plots: 'Interactive RF Plots',
    proof_t: 'Offline Verification Receipt (.rfproof)',
    cert_t: 'Solver Accuracy Certificate',
    kb_t: 'Historical Failure Notes',
    ax_clean: 'AXIOMS CLEAN', ax_flagged: 'AXIOMS FLAGGED',
    ax_int: 'Integrity', ax_pas: 'Passivity', ax_rec: 'Reciprocity', ax_cau: 'Causality',
    ts_sha_lbl: 'Touchstone SHA-256', ct_sha_lbl: 'Contract SHA-256',
    sha_na: 'N/A (in-memory or bounds-only)',
    tip_proof: 'Embeds Touchstone/contract SHA-256 digests and axiom status '
      + 'inside this offline HTML report.',
    tip_sha: 'SHA-256 digest confirming this report matches the exact unmodified source file.',
    tip_cert: 'Read-only upstream solver metadata describing residuals and accuracy estimates.',
    tip_int: 'Integrity: verifies strictly ascending frequencies with zero NaN/Inf entries.',
    tip_pas: 'Passivity: passive networks cannot create energy (max singular value σmax ≤ 1).',
    tip_rec: 'Reciprocity: standard passive media obey S = S^T '
      + '(isolators/circulators/amps exempt).',
    tip_cau: 'Causality: output cannot precede input; narrow sweeps return OUT_OF_SCOPE honestly.',
    tip_oos: 'OUT_OF_SCOPE: honest abstention when required assumptions or bandwidth are missing.',
    pl_mesh_quality: 'Mesh Quality', pl_geometry_spec: 'Geometry Spec',
    pl_gradients: 'Adjoint Gradients', pl_corner_manifest: 'Corner Manifest',
    pl_contract_mask: 'Contract Mask', pl_solver_hints: 'Solver Hints',
    pl_farfield: 'Far-Field Metrics', pl_budget_context: 'Link Budget Context',
    pl_thermal_drift: 'Thermal Drift', pl_calibration_profile: 'Calibration Profile',
    pl_causal_receipt: 'Causal Receipt',
    tip_pl_mesh: 'Read-only tetrahedron count, inverted-element check, and quality metrics.',
    tip_pl_geom: 'Geometric and port dimensions archived for cross-solver reproducibility.',
    tip_pl_grad: 'Adjoint sensitivity gradients exported by the upstream EM solver.',
    tip_pl_corner: 'PVT corner sweep manifest listing corner IDs, paths, and perturbations.',
    tip_pl_mask: 'Frequency-band spec mask exported for downstream adaptive EM sweeps.',
    tip_pl_hints: 'Read-only upstream solver configuration hints.',
    tip_pl_ff: 'Far-field directivity, radiation efficiency, and E/H plane cuts.',
    tip_pl_budget: 'Stage allocation and sensitivity context from the parent link budget.',
    tip_pl_thermal: 'Power-dissipation thermal frequency drift and cold predistortion.',
    tip_pl_cal: 'Correlated substrate permittivity, loss tangent, and etch-bias profile.',
    tip_pl_causal: 'Failure symptom, delta parameters, and verified margin receipt.',
    tip_pl_generic: 'Additional read-only JSON payload embedded inside the .rfpack.zip bundle.',
    ro_hint: 'Hover for live values; drag Bode to zoom, dbl-click reset',
    bode_t: 'Bode S-Parameters (dB)', smith_t: 'Smith Chart (VSWR=2)',
    tdr_t: 'TDR Impedance Z(t) · 50 Ω', static_t: 'Static Vector Plots',
    th_rule: 'Rule ID', th_tier: 'Tier', th_status: 'Status', th_meas: 'Measured',
    th_limit: 'Limit', th_margin: 'Margin', th_freq: 'Worst Freq', th_detail: 'Details',
    foot_fam: 'Family', foot_eng: 'Engine', foot_exit: 'Exit Code', foot_guar: 'Guarantee',
    btn_lang: '中文' }},
}};
let curLang = 'zh', curStatus = 'ALL', zoomRange = null, dragStart = null;
const chartData = {chart_json};
function pal() {{
  const th = document.documentElement.getAttribute('data-theme') || 'paper';
  return PALS[th] || PALS.paper;
}}
function applyLang(l) {{
  curLang = l === 'en' ? 'en' : 'zh';
  try {{ localStorage.setItem('rfac_lang', curLang); }} catch (e) {{}}
  const d = LANGS[curLang];
  document.querySelectorAll('[data-i18n]').forEach(el => {{
    if (d[el.dataset.i18n]) el.textContent = d[el.dataset.i18n];
  }});
  document.querySelectorAll('[data-i18n-title]').forEach(el => {{
    if (d[el.dataset.i18nTitle]) el.setAttribute('title', d[el.dataset.i18nTitle]);
  }});
  const lb = document.getElementById('langBtn'); if (lb) lb.textContent = d.btn_lang;
}}
function toggleLang() {{ applyLang(curLang === 'zh' ? 'en' : 'zh'); }}
function applyTheme(t) {{
  const skin = SKINS.indexOf(t) >= 0 ? t : 'paper';
  document.documentElement.setAttribute('data-theme', skin);
  const b = document.getElementById('themeBtn');
  if (b) b.textContent = skin === 'dark' ? 'Bench Dark' : 'Lab Paper';
  if (chartData) drawAll();
}}
function toggleTheme() {{
  const cur = document.documentElement.getAttribute('data-theme') || 'paper';
  const next = SKINS[(SKINS.indexOf(cur) + 1) % SKINS.length];
  try {{ localStorage.setItem('rfac_skin', next); }} catch (e) {{}}
  applyTheme(next);
}}
function filterRows(status, btn) {{
  curStatus = status;
  document.querySelectorAll('.fbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active'); applyFilters();
}}
function applyFilters() {{
  const q = (document.getElementById('ruleSearch').value || '').toLowerCase();
  document.querySelectorAll('tbody tr').forEach(tr => {{
    const sOk = curStatus === 'ALL' || tr.dataset.status === curStatus;
    const qOk = !q || tr.innerText.toLowerCase().indexOf(q) >= 0;
    tr.style.display = (sOk && qOk) ? '' : 'none';
  }});
}}
function drawBode(hiIdx) {{
  const cv = document.getElementById('cvBode'); if (!cv || !chartData) return;
  const p = pal(), ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height, pl = 44, pr = 14, pt = 14, pb = 26;
  const pw = w - pl - pr, ph = h - pt - pb;
  ctx.clearRect(0, 0, w, h);
  const fAll = chartData.freq_ghz, lo = zoomRange ? zoomRange[0] : 0;
  const hi = zoomRange ? zoomRange[1] : fAll.length - 1, f = fAll.slice(lo, hi + 1);
  const f0 = f[0], f1 = f[f.length - 1], fs = Math.max(f1 - f0, 1e-6);
  const tx = x => pl + (x - f0) / fs * pw;
  const ty = y => pt + (5 - Math.max(-60, Math.min(5, y))) / 65 * ph;
  ctx.strokeStyle = p.grid; ctx.fillStyle = p.axis; ctx.font = '10px ui-monospace, monospace';
  [-60, -40, -20, -10, 0].forEach(g => {{
    ctx.beginPath(); ctx.moveTo(pl, ty(g)); ctx.lineTo(pl + pw, ty(g)); ctx.stroke();
    ctx.fillText(String(g), 8, ty(g) + 3);
  }});
  (chartData.masks || []).forEach(m => {{
    const x1 = tx(Math.max(f0, m.f_lo)), x2 = tx(Math.min(f1, m.f_hi));
    if (x2 <= x1) return;
    const isLe = m.op === '<=' || m.op === '<';
    ctx.fillStyle = 'rgba(198,40,57,0.16)';
    ctx.fillRect(x1, isLe ? ty(5) : ty(m.limit_db), x2 - x1,
      Math.max(2, isLe ? ty(m.limit_db) - ty(5) : ty(-60) - ty(m.limit_db)));
  }});
  function trace(arr, col) {{
    const sub = arr.slice(lo, hi + 1);
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    sub.forEach((v, i) => i ? ctx.lineTo(tx(f[i]), ty(v)) : ctx.moveTo(tx(f[i]), ty(v)));
    ctx.stroke();
  }}
  if (document.getElementById('togS11').checked) trace(chartData.s11_db, p.s11);
  if (chartData.s21_db && document.getElementById('togS21').checked) trace(chartData.s21_db, p.s21);
  const pp = document.getElementById('pairPick');
  if (pp && chartData.pairs && chartData.pairs[pp.value]) {{
    trace(chartData.pairs[pp.value].mag_db, p.s31);
  }}
  ctx.fillStyle = p.axis;
  ctx.fillText(f0.toFixed(2) + ' GHz', pl, h - 8);
  ctx.fillText(f1.toFixed(2) + ' GHz', w - 66, h - 8);
  if (hiIdx != null && hiIdx >= lo && hiIdx <= hi) {{
    const xx = tx(fAll[hiIdx]); ctx.strokeStyle = p.copper; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(xx, pt); ctx.lineTo(xx, pt + ph); ctx.stroke();
    ctx.setLineDash([]);
  }}
}}
function drawSmith(hiIdx) {{
  const cv = document.getElementById('cvSmith'); if (!cv || !chartData) return;
  const p = pal(), ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height, cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.42;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = p.grid; ctx.lineWidth = 1;
  [0.2, 0.5, 1, 2, 5].forEach(rv => {{
    ctx.beginPath(); ctx.arc(cx + rv / (1 + rv) * r, cy, r / (1 + rv), 0, Math.PI * 2);
    ctx.stroke();
  }});
  ctx.beginPath(); ctx.moveTo(cx - r, cy); ctx.lineTo(cx + r, cy); ctx.stroke();
  ctx.strokeStyle = p.edge; ctx.lineWidth = 1.2;
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();
  ctx.strokeStyle = p.copper; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.arc(cx, cy, r / 3, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
  ctx.strokeStyle = p.s11; ctx.lineWidth = 2; ctx.beginPath();
  chartData.s11_re.forEach((re, i) => {{
    const x = cx + re * r, y = cy - chartData.s11_im[i] * r;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }});
  ctx.stroke();
  if (hiIdx != null && hiIdx >= 0) {{
    ctx.fillStyle = p.fail; ctx.beginPath();
    ctx.arc(cx + chartData.s11_re[hiIdx] * r, cy - chartData.s11_im[hiIdx] * r, 4, 0, Math.PI * 2);
    ctx.fill();
  }}
}}
function drawTdr() {{
  const cv = document.getElementById('cvTdr');
  if (!cv || !chartData || !chartData.tdr_ps) return;
  const p = pal(), ctx = cv.getContext('2d');
  const w = cv.width, h = cv.height, pl = 44, pr = 12, pt = 14, pb = 24;
  ctx.clearRect(0, 0, w, h);
  const t = chartData.tdr_ps, z = chartData.tdr_z_ohm;
  const t0 = t[0], t1 = t[t.length - 1], z1 = Math.max(110, Math.max.apply(null, z) + 5);
  const tx = x => pl + (x - t0) / Math.max(t1 - t0, 1) * (w - pl - pr);
  const ty = y => pt + (z1 - y) / Math.max(z1, 1) * (h - pt - pb);
  ctx.strokeStyle = p.copper; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(pl, ty(50)); ctx.lineTo(w - pr, ty(50)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = p.s31; ctx.lineWidth = 2; ctx.beginPath();
  z.forEach((v, i) => i ? ctx.lineTo(tx(t[i]), ty(v)) : ctx.moveTo(tx(t[i]), ty(v)));
  ctx.stroke();
  ctx.fillStyle = p.axis; ctx.font = '10px ui-monospace, monospace';
  ctx.fillText('50Ω', 8, ty(50) + 3);
  ctx.fillText(t0.toFixed(0) + ' ps', pl, h - 7);
  ctx.fillText(t1.toFixed(0) + ' ps', w - 52, h - 7);
}}
function drawAll(hiIdx) {{ drawBode(hiIdx); drawSmith(hiIdx); drawTdr(); }}
function bindHover() {{
  if (!chartData) return;
  const ro = document.getElementById('hoverReadout'), cb = document.getElementById('cvBode');
  if (cb) {{
    cb.addEventListener('mousedown', e => {{ dragStart = e.offsetX; }});
    cb.addEventListener('mouseup', e => {{
      if (dragStart === null) return;
      const x0 = Math.min(dragStart, e.offsetX), x1 = Math.max(dragStart, e.offsetX);
      dragStart = null; if (x1 - x0 < 16) return;
      const rect = cb.getBoundingClientRect(), sx = cb.width / Math.max(rect.width, 1);
      const lo = zoomRange ? zoomRange[0] : 0;
      const hi = zoomRange ? zoomRange[1] : chartData.freq_ghz.length - 1;
      const a = Math.max(0, lo + Math.floor(((x0 * sx - 44) / (cb.width - 58)) * (hi - lo)));
      const b = Math.min(chartData.freq_ghz.length - 1,
        lo + Math.ceil(((x1 * sx - 44) / (cb.width - 58)) * (hi - lo)));
      if (b > a + 1) {{ zoomRange = [a, b]; drawAll(); }}
    }});
    cb.addEventListener('dblclick', () => {{ zoomRange = null; drawAll(); }});
    cb.addEventListener('mousemove', e => {{
      if (dragStart !== null) return;
      const rect = cb.getBoundingClientRect();
      const px = (e.clientX - rect.left) * (cb.width / Math.max(rect.width, 1));
      const lo = zoomRange ? zoomRange[0] : 0;
      const hi = zoomRange ? zoomRange[1] : chartData.freq_ghz.length - 1;
      const frac = Math.max(0, Math.min(1, (px - 44) / (cb.width - 58)));
      const idx = lo + Math.round(frac * (hi - lo));
      const s21 = chartData.s21_db ? ' | S21=' + chartData.s21_db[idx].toFixed(2) + 'dB' : '';
      const re = chartData.s11_re[idx], im = chartData.s11_im[idx];
      const den = Math.pow(1 - re, 2) + im * im;
      const zRe = den > 1e-6 ? 50 * (1 - re * re - im * im) / den : 9999;
      const zIm = den > 1e-6 ? 50 * (2 * im) / den : 0;
      ro.textContent = 'f=' + chartData.freq_ghz[idx].toFixed(3) + 'GHz | S11=' +
        chartData.s11_db[idx].toFixed(2) + 'dB' + s21 + ' | Z=' +
        zRe.toFixed(1) + (zIm >= 0 ? '+' : '') + zIm.toFixed(1) + 'jΩ';
      drawAll(idx);
    }});
  }}
  ['togS11', 'togS21', 'pairPick'].forEach(id => {{
    const el = document.getElementById(id); if (el) el.addEventListener('change', () => drawAll());
  }});
}}
(function() {{
  let s = 'dark', l = 'zh';
  try {{ s = localStorage.getItem('rfac_skin') || 'dark';
         l = localStorage.getItem('rfac_lang') || 'zh'; }} catch (e) {{}}
  applyTheme(s); applyLang(l); bindHover();
}})();
</script>
</body>
</html>
"""
