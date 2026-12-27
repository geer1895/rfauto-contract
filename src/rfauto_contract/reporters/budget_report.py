"""Standalone zero-CDN Markdown, SVG, and HTML renderers for cascaded RF link budgets."""

from __future__ import annotations

import html
import math
from typing import TYPE_CHECKING

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.reporters.design_tokens import render_theme_css

if TYPE_CHECKING:
    from rfauto_contract.services.budget import LinkBudgetResult


def _fmt_opt(val: float | None, unit: str = "", prec: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:.{prec}f}{(' ' + unit) if unit else ''}"


def _fmt_pct(frac: float | None) -> str:
    if frac is None or not math.isfinite(frac):
        return "—"
    return f"{frac * 100.0:.1f}%"


def render_budget_markdown(result: LinkBudgetResult) -> str:
    """Render a clean PR-friendly Markdown report for a cascaded RF link budget."""
    lines = [
        f"## Link Budget: {result.name}",
        "",
        f"- **Status**: `{result.overall_status.value}` (exit_code `{result.exit_code}`)",
        f"- **Total Gain**: {_fmt_opt(result.total_gain_db, 'dB')} | "
        f"**Cascaded NF**: {_fmt_opt(result.total_nf_db, 'dB')} | "
        f"**IIP3 (power-sum)**: {_fmt_opt(result.total_iip3_dbm, 'dBm')} | "
        f"**IIP3 (coherent)**: {_fmt_opt(result.coherent_iip3_dbm, 'dBm')}",
        f"- **SFDR**: {_fmt_opt(result.sfdr_db, 'dB')} | "
        f"**MDS**: {_fmt_opt(result.mds_dbm, 'dBm')} | "
        f"**EVM Floor**: {_fmt_opt(result.evm_floor_pct, '%')}",
        f"- **Bottlenecks**: NF=`{result.nf_bottleneck_stage or '—'}` | "
        f"Linearity=`{result.linearity_bottleneck_stage or '—'}` | "
        f"Overall=`{result.bottleneck_stage or '—'}`",
        "",
        "| # | Stage | Kind | Gain (dB) | NF (dB) | IIP3 (dBm) | Cum G | Cum NF | Cum IIP3 | "
        "Noise % | IM3 % |",
        "| - | ----- | ---- | --------- | ------- | ---------- | ----- | ------ | -------- | "
        "------- | ----- |",
    ]
    for r in result.stages:
        lines.append(
            f"| {r.index} | {r.name} | {r.kind} | {_fmt_opt(r.gain_db)} | {_fmt_opt(r.nf_db)} | "
            f"{_fmt_opt(r.iip3_dbm)} | {_fmt_opt(r.cum_gain_db)} | {_fmt_opt(r.cum_nf_db)} | "
            f"{_fmt_opt(r.cum_iip3_dbm)} | {_fmt_pct(r.noise_contrib_frac)} | "
            f"{_fmt_pct(r.distortion_contrib_frac)} |"
        )
    if any(
        r.d_nf_sys_db_per_db_nf is not None
        or r.d_iip3_sys_db_per_db_iip3 is not None
        or r.d_iip3_sys_db_per_db_gain is not None
        for r in result.stages
    ):
        lines.extend(
            [
                "",
                "### Margin Elasticity & Sensitivity Attribution (dB/dB)",
                "",
                "| # | Stage | dNF_sys/dNF_k | dIIP3_sys/dIIP3_k | dIIP3_sys/dG_k |",
                "| - | ----- | ------------- | ----------------- | -------------- |",
            ]
        )
        for r in result.stages:
            lines.append(
                f"| {r.index} | {r.name} | {_fmt_opt(r.d_nf_sys_db_per_db_nf, prec=4)} | "
                f"{_fmt_opt(r.d_iip3_sys_db_per_db_iip3, prec=4)} | "
                f"{_fmt_opt(r.d_iip3_sys_db_per_db_gain, prec=4)} |"
            )
    if any(r.source_kind != "scalar" for r in result.stages):
        lines.extend(
            [
                "",
                "### Measured 2-Port Stages (50 Ohm Power-Wave Cascade)",
                "",
                (
                    "| # | Stage | Source | f_eval (GHz) | VSWR_in | ML (dB) | G_a (dB) "
                    "| Noise Model |"
                ),
                (
                    "| - | ----- | ------ | ------------ | ------- | ------- | -------- "
                    "| ----------- |"
                ),
            ]
        )
        for r in result.stages:
            if r.source_kind == "scalar":
                continue
            fe_str = f"{r.eval_freq_hz / 1e9:.4g}" if r.eval_freq_hz is not None else "—"
            lines.append(
                f"| {r.index} | {r.name} | `{r.source_kind}` | {fe_str} | "
                f"{_fmt_opt(r.vswr_in)} | {_fmt_opt(r.mismatch_loss_db)} | "
                f"{_fmt_opt(r.available_gain_db)} | `{r.noise_model or '—'}` |"
            )
    if result.results:
        lines.extend(["", "### Target Checks", "", "| Rule | Status | Measured | Limit | Margin |"])
        lines.append("| ---- | ------ | -------- | ----- | ------ |")
        for c in result.results:
            lines.append(
                f"| `{c.rule_id}` | **{c.status.value}** | "
                f"{_fmt_opt(c.measured, c.units)} | {_fmt_opt(c.limit, c.units)} | "
                f"{_fmt_opt(c.margin, c.units)} |"
            )
    return "\n".join(lines) + "\n"


def _render_waterfall_svg(result: LinkBudgetResult) -> str:
    width, height = 820, 260
    pl, pr, pt, pb = 58, 58, 36, 48
    pw = width - pl - pr
    ph = height - pt - pb
    rows = result.stages
    n = len(rows)
    if n == 0:
        return f'<svg viewBox="0 0 {width} {height}" width="100%"></svg>'

    def _tx(i: int) -> float:
        return pl + (pw / 2.0 if n == 1 else i / (n - 1) * pw)

    left_vals = [v for r in rows for v in (r.cum_gain_db, r.cum_nf_db) if v is not None]
    y_min = min([0.0, *left_vals]) - 2.0
    y_max = max([10.0, *left_vals]) + 4.0

    right_vals = [r.cum_iip3_dbm for r in rows if r.cum_iip3_dbm is not None]
    if result.coherent_iip3_dbm is not None:
        right_vals.append(result.coherent_iip3_dbm)
    i_min = (min(right_vals) - 4.0) if right_vals else -20.0
    i_max = (max(right_vals) + 4.0) if right_vals else 20.0
    if i_max - i_min < 4.0:
        i_min -= 2.0
        i_max += 2.0

    def _ty_l(v: float) -> float:
        return pt + (y_max - v) / max(y_max - y_min, 1.0) * ph

    def _ty_r(v: float) -> float:
        return pt + (i_max - v) / max(i_max - i_min, 1.0) * ph

    parts = [
        f'<svg class="wf-svg" viewBox="0 0 {width} {height}" width="100%">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="var(--plot)" rx="6"/>',
    ]
    for step in range(5):
        frac = step / 4.0
        yy = pt + frac * ph
        lv = y_max - frac * (y_max - y_min)
        rv = i_max - frac * (i_max - i_min)
        parts.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{pl + pw}" y2="{yy:.1f}" '
            'stroke="var(--grid-major)" stroke-width="1"/>'
            f'<text x="{pl - 8}" y="{yy + 3.5:.1f}" text-anchor="end" fill="var(--t3)" '
            f'font-size="10" font-family="ui-monospace,Consolas,monospace">{lv:.1f}</text>'
            f'<text x="{pl + pw + 8}" y="{yy + 3.5:.1f}" text-anchor="start" fill="var(--copper)" '
            f'font-size="10" font-family="ui-monospace,Consolas,monospace">{rv:.1f}</text>'
        )

    g_pts = " ".join(
        f"{_tx(i):.1f},{_ty_l(r.cum_gain_db):.1f}"
        for i, r in enumerate(rows)
        if r.cum_gain_db is not None
    )
    nf_pts = " ".join(
        f"{_tx(i):.1f},{_ty_l(r.cum_nf_db):.1f}"
        for i, r in enumerate(rows)
        if r.cum_nf_db is not None
    )
    ip_pts = " ".join(
        f"{_tx(i):.1f},{_ty_r(r.cum_iip3_dbm):.1f}"
        for i, r in enumerate(rows)
        if r.cum_iip3_dbm is not None
    )
    if g_pts:
        parts.append(
            f'<polyline fill="none" stroke="var(--s21)" stroke-width="2.2" points="{g_pts}"/>'
        )
    if nf_pts:
        parts.append(
            '<polyline fill="none" stroke="var(--pass)" stroke-width="2.2" '
            f'stroke-dasharray="5 3" points="{nf_pts}"/>'
        )
    if ip_pts:
        parts.append(
            f'<polyline fill="none" stroke="var(--copper)" stroke-width="2.2" points="{ip_pts}"/>'
        )
    if result.coherent_iip3_dbm is not None:
        cy = _ty_r(result.coherent_iip3_dbm)
        parts.append(
            f'<line x1="{pl}" y1="{cy:.1f}" x2="{pl + pw}" y2="{cy:.1f}" '
            'stroke="var(--fail)" stroke-width="1.2" stroke-dasharray="3 3"/>'
        )

    for i, r in enumerate(rows):
        xx = _tx(i)
        is_bn = r.name == result.bottleneck_stage
        lbl_col = "var(--fail)" if is_bn else "var(--t2)"
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt + ph}" '
            'stroke="var(--grid)" stroke-width="1" stroke-dasharray="2 3"/>'
        )
        if r.cum_gain_db is not None:
            parts.append(
                f'<circle cx="{xx:.1f}" cy="{_ty_l(r.cum_gain_db):.1f}" r="3.8" fill="var(--s21)"/>'
            )
        if r.cum_nf_db is not None:
            parts.append(
                f'<circle cx="{xx:.1f}" cy="{_ty_l(r.cum_nf_db):.1f}" r="3.8" fill="var(--pass)"/>'
            )
        if r.cum_iip3_dbm is not None:
            parts.append(
                f'<circle cx="{xx:.1f}" cy="{_ty_r(r.cum_iip3_dbm):.1f}" '
                'r="3.8" fill="var(--copper)"/>'
            )
        parts.append(
            f'<text x="{xx:.1f}" y="{pt + ph + 16}" text-anchor="middle" fill="{lbl_col}" '
            f'font-size="10.5" font-weight="600">{html.escape(r.name)}</text>'
            f'<text x="{xx:.1f}" y="{pt + ph + 30}" text-anchor="middle" fill="var(--t3)" '
            f'font-size="9.5" font-family="ui-monospace,Consolas,monospace">'
            f"{html.escape(r.kind)}</text>"
        )

    parts.append(
        f'<text x="{pl}" y="18" fill="var(--s21)" font-size="10.5" font-weight="600">'
        "Cum Gain (dB)</text>"
        f'<text x="{pl + 105}" y="18" fill="var(--pass)" font-size="10.5" font-weight="600">'
        "Cum NF (dB)</text>"
        f'<text x="{pl + pw}" y="18" text-anchor="end" fill="var(--copper)" '
        'font-size="10.5" font-weight="600">Cum IIP3 (dBm)</text>'
        f'<line x1="{pl}" y1="{pt + ph}" x2="{pl + pw}" y2="{pt + ph}" '
        'stroke="var(--border-strong)" stroke-width="1"/>'
        "</svg>"
    )
    return "".join(parts)


def _render_tornado_svg(result: LinkBudgetResult) -> str:
    """Render a zero-CDN inline SVG Tornado sensitivity chart (dB/dB elasticities)."""
    rows = [
        r
        for r in result.stages
        if r.d_nf_sys_db_per_db_nf is not None
        or r.d_iip3_sys_db_per_db_iip3 is not None
        or r.d_iip3_sys_db_per_db_gain is not None
    ]
    if not rows:
        return ""

    ranked = sorted(
        rows,
        key=lambda r: max(
            abs(r.d_nf_sys_db_per_db_nf or 0.0),
            abs(r.d_iip3_sys_db_per_db_iip3 or 0.0),
            abs(r.d_iip3_sys_db_per_db_gain or 0.0),
        ),
        reverse=True,
    )
    width = 820
    row_h = 34
    pl, pr, pt, pb = 128, 42, 34, 34
    ph = max(1, len(ranked)) * row_h
    height = pt + ph + pb
    pw = width - pl - pr
    x_zero = pl + pw * 0.5
    max_abs = max(
        [
            1.0,
            *(
                abs(v)
                for r in ranked
                for v in (
                    r.d_nf_sys_db_per_db_nf,
                    r.d_iip3_sys_db_per_db_iip3,
                    r.d_iip3_sys_db_per_db_gain,
                )
                if v is not None and math.isfinite(v)
            ),
        ]
    )
    half_w = pw * 0.46

    def _sx(val: float) -> float:
        return x_zero + (val / max_abs) * half_w

    parts = [
        f'<svg class="wf-svg" viewBox="0 0 {width} {height}" width="100%">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="var(--plot)" rx="6"/>',
    ]
    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        tv = tick * max_abs
        xx = _sx(tv)
        stroke = "var(--border-strong)" if tick == 0.0 else "var(--grid-major)"
        sw = "1.2" if tick == 0.0 else "0.9"
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt + ph}" '
            f'stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{xx:.1f}" y="{pt + ph + 16}" text-anchor="middle" fill="var(--t3)" '
            f'font-size="9.5" font-family="ui-monospace,Consolas,monospace">{tv:+.2f}</text>'
        )

    bar_h = 7.5
    for idx_r, r in enumerate(ranked):
        yc = pt + idx_r * row_h + row_h * 0.5
        if idx_r > 0:
            yy_sep = pt + idx_r * row_h
            parts.append(
                f'<line x1="{pl}" y1="{yy_sep:.1f}" x2="{pl + pw}" y2="{yy_sep:.1f}" '
                'stroke="var(--grid)" stroke-width="0.8"/>'
            )
        parts.append(
            f'<text x="{pl - 10}" y="{yc + 3.5:.1f}" text-anchor="end" fill="var(--t2)" '
            f'font-size="10.5" font-weight="600">{html.escape(r.name)}</text>'
        )
        bars = [
            (r.d_nf_sys_db_per_db_nf, yc - 11.0, "var(--pass)", "dNF/dNF_k"),
            (r.d_iip3_sys_db_per_db_iip3, yc - 3.5, "var(--copper)", "dIIP3/dIIP3_k"),
            (r.d_iip3_sys_db_per_db_gain, yc + 4.0, "var(--fail)", "dIIP3/dG_k"),
        ]
        for val, by, col, lbl in bars:
            if val is None or not math.isfinite(val) or abs(val) < 1e-12:
                continue
            bx_end = _sx(val)
            bx = min(x_zero, bx_end)
            bw_px = max(1.5, abs(bx_end - x_zero))
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw_px:.1f}" height="{bar_h:.1f}" '
                f'rx="2" fill="{col}" fill-opacity="0.88">'
                f"<title>{html.escape(r.name)} {lbl} = {val:+.4f} dB/dB</title></rect>"
            )

    parts.append(
        f'<text x="{pl}" y="18" fill="var(--fail)" font-size="10" font-weight="600">'
        "dIIP3_sys / dG_k (dB/dB)</text>"
        f'<text x="{x_zero:.1f}" y="18" text-anchor="middle" fill="var(--pass)" '
        'font-size="10" font-weight="600">dNF_sys / dNF_k</text>'
        f'<text x="{pl + pw}" y="18" text-anchor="end" fill="var(--copper)" '
        'font-size="10" font-weight="600">dIIP3_sys / dIIP3_k (dB/dB)</text>'
        f'<text x="{x_zero:.1f}" y="{height - 6}" text-anchor="middle" fill="var(--t3)" '
        'font-size="9.5">dB / dB</text>'
        "</svg>"
    )
    return "".join(parts)


def render_budget_html(result: LinkBudgetResult) -> str:
    """Render a standalone zero-CDN bilingual dual-theme HTML link budget report."""
    esc = html.escape
    theme_css = render_theme_css(brace_escape=False)
    svg = _render_waterfall_svg(result)
    tornado_svg = _render_tornado_svg(result)
    status_color = (
        "var(--pass)"
        if result.exit_code == 0 and result.overall_status == CheckStatus.PASS
        else "var(--partial)"
        if result.exit_code == 0
        else "var(--fail)"
    )

    stage_rows = "".join(
        "<tr>"
        f"<td>{r.index}</td>"
        f"<td><strong>{esc(r.name)}</strong>"
        f"{' <span class=bn>BN</span>' if r.name == result.bottleneck_stage else ''}</td>"
        f"<td><code>{esc(r.kind)}</code></td>"
        f"<td class=num>{esc(_fmt_opt(r.gain_db))}</td>"
        f"<td class=num>{esc(_fmt_opt(r.nf_db))}</td>"
        f"<td class=num>{esc(_fmt_opt(r.iip3_dbm))}</td>"
        f"<td class=num>{esc(_fmt_opt(r.cum_gain_db))}</td>"
        f"<td class=num>{esc(_fmt_opt(r.cum_nf_db))}</td>"
        f"<td class=num>{esc(_fmt_opt(r.cum_iip3_dbm))}</td>"
        f"<td class=num>{esc(_fmt_pct(r.noise_contrib_frac))}</td>"
        f"<td class=num>{esc(_fmt_pct(r.distortion_contrib_frac))}</td>"
        f"<td class=num>{esc(_fmt_opt(r.d_nf_sys_db_per_db_nf, prec=3))}</td>"
        f"<td class=num>{esc(_fmt_opt(r.d_iip3_sys_db_per_db_iip3, prec=3))}</td>"
        f"<td class=num>{esc(_fmt_opt(r.d_iip3_sys_db_per_db_gain, prec=3))}</td>"
        "</tr>"
        for r in result.stages
    )

    check_rows = "".join(
        "<tr>"
        f"<td><code>{esc(c.rule_id)}</code></td>"
        f"<td><strong>{esc(c.status.value)}</strong></td>"
        f"<td class=num>{esc(_fmt_opt(c.measured, c.units))}</td>"
        f"<td class=num>{esc(_fmt_opt(c.limit, c.units))}</td>"
        f"<td class=num>{esc(_fmt_opt(c.margin, c.units))}</td>"
        f"<td>{esc(c.message)}</td>"
        "</tr>"
        for c in result.results
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rfauto-contract — {esc(result.name)}</title>
<style>
{theme_css}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 20px; background: var(--canvas); color: var(--t1);
  font-family: "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei UI", system-ui, sans-serif;
}}
.wrap {{ max-width: 1120px; margin: 0 auto; display: grid; gap: 14px; }}
.card {{
  background: var(--surface); border: 1px solid var(--bezel); border-radius: 8px; overflow: hidden;
}}
.head {{
  display: flex; justify-content: space-between; align-items: center; gap: 10px;
  padding: 12px 16px; border-bottom: 1px solid var(--border); flex-wrap: wrap;
}}
.head h1, .head h2 {{ margin: 0; font-size: 15px; }}
.toolbar {{ display: flex; gap: 8px; align-items: center; }}
.body {{ padding: 14px 16px; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; }}
.kpi {{
  background: var(--raised); border: 1px solid var(--border);
  border-radius: 6px; padding: 10px 12px;
}}
.kpi .lbl {{ font-size: 11px; color: var(--t3); display: block; }}
.kpi .val {{ font-size: 17px; font-weight: 700; font-family: ui-monospace, Consolas, monospace; }}
.scroll {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; }}
th, td {{ border-bottom: 1px solid var(--border); padding: 7px 8px; text-align: left; }}
th {{ font-size: 11px; color: var(--t3); background: var(--raised); white-space: nowrap; }}
td.num {{ font-family: ui-monospace, Consolas, monospace; text-align: right; white-space: nowrap; }}
.badge {{
  padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
  color: {status_color}; border: 1px solid currentColor;
}}
.bn {{
  font-size: 10px; padding: 1px 5px; border-radius: 4px;
  background: var(--fail-soft); color: var(--fail); font-weight: 700;
}}
.btn {{
  padding: 5px 10px; border-radius: 5px; border: 1px solid var(--border-strong);
  background: var(--raised); color: var(--t1); cursor: pointer; font-size: 12px;
}}
.wf-svg {{ display: block; max-width: 100%; height: auto; }}
.note {{ font-size: 11.5px; color: var(--t3); margin: 8px 0 0; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="head">
      <h1><span data-i18n="title">级联链路预算报告</span> · {esc(result.name)}</h1>
      <div class="toolbar">
        <span class="badge">{esc(result.overall_status.value)} (exit {result.exit_code})</span>
        <button class="btn" id="langBtn" onclick="toggleLang()">EN</button>
        <button class="btn" id="thBtn" onclick="toggleTheme()">Bench Dark</button>
      </div>
    </div>
    <div class="body">
      <div class="kpis">
        <div class="kpi">
          <span class="lbl" data-i18n="k_gain">总增益</span>
          <span class="val">{esc(_fmt_opt(result.total_gain_db, "dB"))}</span>
        </div>
        <div class="kpi">
          <span class="lbl" data-i18n="k_nf">级联噪声系数</span>
          <span class="val">{esc(_fmt_opt(result.total_nf_db, "dB"))}</span>
        </div>
        <div class="kpi">
          <span class="lbl" data-i18n="k_iip3">IIP3 (功率叠加)</span>
          <span class="val">{esc(_fmt_opt(result.total_iip3_dbm, "dBm"))}</span>
        </div>
        <div class="kpi">
          <span class="lbl" data-i18n="k_sfdr">动态范围 SFDR</span>
          <span class="val">{esc(_fmt_opt(result.sfdr_db, "dB"))}</span>
        </div>
        <div class="kpi">
          <span class="lbl" data-i18n="k_mds">灵敏度底限 MDS</span>
          <span class="val">{esc(_fmt_opt(result.mds_dbm, "dBm"))}</span>
        </div>
        <div class="kpi">
          <span class="lbl" data-i18n="k_bn">总体瓶颈级</span>
          <span class="val">{esc(result.bottleneck_stage or "—")}</span>
        </div>
      </div>
      <div style="margin-top:14px">{svg}</div>
      <p class="note" data-i18n="note">
        基于 SymPy 核验公式的离线派生计算（零外网依赖）。
        虚线红线表示保守相干电压叠加 IIP3 警示边界。
      </p>
    </div>
  </div>
  <div class="card">
    <div class="head"><h2 data-i18n="t_tornado">裕度弹性与灵敏度龙卷风图 (dB/dB)</h2></div>
    <div class="body">
      {tornado_svg}
      <p class="note" data-i18n="tornado_note">
        解析偏导数：每增加 +1 dB 单级 NF / IIP3 / 增益时，系统总 NF 与输入参考 IIP3 的变化量。
      </p>
    </div>
  </div>
  <div class="card">
    <div class="head"><h2 data-i18n="t_stages">逐级级联明细与贡献占比</h2></div>
    <div class="body scroll">
      <table>
        <thead><tr>
          <th>#</th><th data-i18n="th_stage">级名称</th><th data-i18n="th_kind">类型</th>
          <th>Gain (dB)</th><th>NF (dB)</th><th>IIP3 (dBm)</th>
          <th>Cum G</th><th>Cum NF</th><th>Cum IIP3</th>
          <th data-i18n="th_nc">噪声占比</th><th data-i18n="th_dc">失真占比</th>
          <th>dNF/dNFk</th><th>dIIP3/dIIP3k</th><th>dIIP3/dGk</th>
        </tr></thead>
        <tbody>{stage_rows}</tbody>
      </table>
    </div>
  </div>
  <div class="card">
    <div class="head"><h2 data-i18n="t_checks">系统目标核验结果</h2></div>
    <div class="body scroll">
      <table>
        <thead><tr>
          <th data-i18n="th_rule">规则</th><th data-i18n="th_st">状态</th>
          <th data-i18n="th_meas">实测 / 计算值</th><th data-i18n="th_lim">目标门限</th>
          <th data-i18n="th_mgn">安全裕度</th><th data-i18n="th_msg">说明</th>
        </tr></thead>
        <tbody>{check_rows}</tbody>
      </table>
    </div>
  </div>
</div>
<script>
const LANGS = {{
  zh: {{
    title: '级联链路预算报告',
    k_gain: '总增益', k_nf: '级联噪声系数', k_iip3: 'IIP3 (功率叠加)',
    k_sfdr: '动态范围 SFDR', k_mds: '灵敏度底限 MDS', k_bn: '总体瓶颈级',
    t_tornado: '裕度弹性与灵敏度龙卷风图 (dB/dB)',
    tornado_note:
      '解析偏导数：每增加 +1 dB 单级 NF / IIP3 / 增益时，' +
      '系统总 NF 与输入参考 IIP3 的变化量。',
    t_stages: '逐级级联明细与贡献占比', t_checks: '系统目标核验结果',
    th_stage: '级名称', th_kind: '类型', th_nc: '噪声占比', th_dc: '失真占比',
    th_rule: '规则', th_st: '状态', th_meas: '实测 / 计算值', th_lim: '目标门限',
    th_mgn: '安全裕度', th_msg: '说明',
    note:
      '基于 SymPy 核验公式的离线派生计算（零外网依赖）。' +
      '虚线红线表示保守相干电压叠加 IIP3 警示边界。',
    lang_btn: 'EN',
  }},
  en: {{
    title: 'Cascaded Link Budget Report',
    k_gain: 'Total Gain', k_nf: 'Cascaded NF', k_iip3: 'IIP3 (Power-Sum)',
    k_sfdr: 'SFDR', k_mds: 'MDS Floor', k_bn: 'Bottleneck Stage',
    t_tornado: 'Margin Elasticity & Sensitivity Tornado (dB/dB)',
    tornado_note:
      'Analytic partial derivatives: system NF and input-referred IIP3 shift ' +
      'per +1 dB stage NF / IIP3 / gain perturbation.',
    t_stages: 'Per-Stage Cascade & Attribution', t_checks: 'System Target Checks',
    th_stage: 'Stage', th_kind: 'Kind', th_nc: 'Noise %', th_dc: 'IM3 %',
    th_rule: 'Rule', th_st: 'Status', th_meas: 'Computed', th_lim: 'Limit',
    th_mgn: 'Margin', th_msg: 'Message',
    note:
      'Derived analytical budget using SymPy-verified bounds (zero-CDN). ' +
      'Red dashed line marks coherent voltage-sum IIP3 warning bound.',
    lang_btn: '中文',
  }},
}};
let curLang = 'zh';
function applyLang(l) {{
  curLang = l === 'en' ? 'en' : 'zh';
  document.documentElement.lang = curLang === 'zh' ? 'zh-CN' : 'en';
  const d = LANGS[curLang];
  document.querySelectorAll('[data-i18n]').forEach(el => {{
    if (d[el.dataset.i18n]) el.textContent = d[el.dataset.i18n];
  }});
  document.getElementById('langBtn').textContent = d.lang_btn;
}}
function toggleLang() {{ applyLang(curLang === 'zh' ? 'en' : 'zh'); }}
function toggleTheme() {{
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  const next = cur === 'dark' ? 'paper' : 'dark';
  document.documentElement.setAttribute('data-theme', next);
  document.getElementById('thBtn').textContent = next === 'dark' ? 'Bench Dark' : 'Lab Paper';
}}
applyLang('zh');
</script>
</body>
</html>
"""
