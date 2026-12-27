"""Concise zero-CDN HTML & Markdown report renderer for pre-flight feasibility screening."""

from __future__ import annotations

import html
import math
from typing import Any

from rfauto_contract.reporters.design_tokens import render_theme_css


def render_feasibility_markdown(data: dict[str, Any]) -> str:
    """Render a compact Markdown summary of per-rule single-bound feasibility checks."""
    inp = data["inputs"]
    axes = data["axes"]
    lines = [
        f"## Pre-Flight Physical Feasibility — f0={inp['f_ghz']} GHz, FBW={inp['bw_frac']}",
        "",
        "| Bound | Status | Summary | Provenance |",
        "| ----- | ------ | ------- | ---------- |",
    ]
    bf = axes["bode_fano"]
    chu = axes["chu_harrington"]
    cohn = axes["cohn_loss"]
    friis = axes["friis_noise"]
    lines.append(
        f"| Bode-Fano | `{bf['status']}` | RL ceiling {bf['rl_ceiling_db']} dB "
        f"(|Gamma|min={bf['min_gamma']}) | {bf['provenance']} |"
    )
    lines.append(
        f"| Chu-Harrington | `{chu['status']}` | min ka={chu['min_ka_required']} "
        f"(FBW@ka=0.5: {chu['max_fbw_at_ka_0p5']}) | {chu['provenance']} |"
    )
    cohn_sum = (
        f"IL3={cohn['il_order3_db']} dB, IL5={cohn['il_order5_db']} dB (Qu={cohn['qu_assumed']})"
        if cohn.get("il_order3_db") is not None
        else str(cohn.get("reason", "OUT_OF_SCOPE"))
    )
    lines.append(f"| Cohn Loss | `{cohn['status']}` | {cohn_sum} | {cohn['provenance']} |")
    lines.append(
        f"| Friis Noise | `{friis['status']}` | NF floor {friis['system_nf_floor_db']} dB "
        f"(pre-loss={friis['pre_loss_db']} dB) | {friis['provenance']} |"
    )
    relax = data.get("minimal_relaxations") or []
    if relax:
        lines.extend(["", "### Constraint Relaxation Hints", ""])
        for item in relax:
            lines.append(f"- **[{item['kind']}]** {item['summary']}")
    return "\n".join(lines) + "\n"


def render_feasibility_html(data: dict[str, Any]) -> str:
    """Render a minimal zero-CDN dual-theme SVG radar HTML for single-bound feasibility."""
    esc = html.escape
    theme_css = render_theme_css(brace_escape=False)
    axes = data["axes"]
    labels = [
        ("Bode-Fano", float(axes["bode_fano"]["score"]), axes["bode_fano"]["status"]),
        (
            "Chu-Harrington",
            float(axes["chu_harrington"]["score"]),
            axes["chu_harrington"]["status"],
        ),
        ("Cohn Loss", float(axes["cohn_loss"]["score"]), axes["cohn_loss"]["status"]),
        ("Friis Noise", float(axes["friis_noise"]["score"]), axes["friis_noise"]["status"]),
    ]

    cx, cy, radius = 260.0, 165.0, 96.0
    angles = [-math.pi / 2.0, 0.0, math.pi / 2.0, math.pi]

    def _pt(r_frac: float, angle: float) -> tuple[float, float]:
        return cx + radius * r_frac * math.cos(angle), cy + radius * r_frac * math.sin(angle)

    grid = "".join(
        '<polygon points="'
        + " ".join(f"{_pt(r, a)[0]:.1f},{_pt(r, a)[1]:.1f}" for a in angles)
        + '" fill="none" stroke="var(--grid-major)" stroke-width="1"/>'
        for r in (0.25, 0.5, 0.75, 1.0)
    )
    spokes = "".join(
        f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{_pt(1.0, a)[0]:.1f}" y2="{_pt(1.0, a)[1]:.1f}" '
        'stroke="var(--border-strong)" stroke-width="1"/>'
        for a in angles
    )
    pts: list[str] = []
    dots: list[str] = []
    lbls: list[str] = []
    for (name, score, status), a in zip(labels, angles, strict=True):
        dx, dy = _pt(max(0.05, min(1.0, score)), a)
        pts.append(f"{dx:.1f},{dy:.1f}")
        dots.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="4" fill="var(--int)"/>')
        lx, ly = _pt(1.24, a)
        anchor = "start" if math.cos(a) > 0.3 else ("end" if math.cos(a) < -0.3 else "middle")
        lbls.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" fill="var(--t1)" '
            f'font-size="11.5" font-weight="600">{esc(name)} '
            f'<tspan fill="var(--t3)" font-weight="400">({score * 100:.0f}% · {esc(str(status))})'
            "</tspan></text>"
        )
    radar_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 520 330" '
        'width="100%" style="max-width:520px;display:block;margin:0 auto">'
        + grid
        + spokes
        + f'<polygon points="{" ".join(pts)}" fill="var(--int-soft)" stroke="var(--int)" '
        'stroke-width="2"/>'
        + "".join(dots)
        + "".join(lbls)
        + "</svg>"
    )

    inp = data["inputs"]
    cohn = axes["cohn_loss"]
    cohn_val = (
        f"IL3={cohn['il_order3_db']} dB, IL5={cohn['il_order5_db']} dB (Qu={cohn['qu_assumed']})"
        if cohn.get("il_order3_db") is not None
        else str(cohn.get("reason", "OUT_OF_SCOPE"))
    )
    rows = [
        (
            "Bode-Fano",
            axes["bode_fano"]["status"],
            f"RL ceiling {axes['bode_fano']['rl_ceiling_db']} dB",
        ),
        (
            "Chu-Harrington",
            axes["chu_harrington"]["status"],
            f"min ka = {axes['chu_harrington']['min_ka_required']}",
        ),
        ("Cohn Loss", cohn["status"], cohn_val),
        (
            "Friis Noise",
            axes["friis_noise"]["status"],
            f"NF floor = {axes['friis_noise']['system_nf_floor_db']} dB",
        ),
    ]
    rows_html = "".join(
        f"<tr><td><strong>{esc(n)}</strong></td><td><code>{esc(str(s))}</code></td>"
        f"<td>{esc(v)}</td></tr>"
        for n, s, v in rows
    )
    relax = data.get("minimal_relaxations") or []
    relax_html = (
        "<ul>" + "".join(f"<li>{esc(str(r['summary']))}</li>" for r in relax) + "</ul>"
        if relax
        else "<p>All evaluated single-bound checks passed.</p>"
    )
    return (
        '<!DOCTYPE html><html lang="en" data-theme="dark"><head><meta charset="utf-8">'
        "<title>rfauto-contract — Feasibility</title>"
        f"<style>{theme_css}"
        "body{margin:0;padding:20px;background:var(--canvas);color:var(--t1);"
        "font-family:system-ui,sans-serif;}"
        ".card{max-width:860px;margin:0 auto;background:var(--surface);"
        "border:1px solid var(--bezel);border-radius:8px;padding:16px;}"
        "table{width:100%;border-collapse:collapse;margin-top:12px;font-size:13px;}"
        "th,td{border-bottom:1px solid var(--border);padding:8px;text-align:left;}"
        "</style></head><body><div class=\"card\">"
        f"<h2>Pre-Flight Feasibility · f0={inp['f_ghz']} GHz · FBW={inp['bw_frac']}</h2>"
        f"{radar_svg}"
        "<table><thead><tr><th>Bound</th><th>Status</th><th>Estimate</th></tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
        f"<h3>Constraint Relaxation Hints</h3>{relax_html}"
        "<p style=\"color:var(--t3);font-size:11px\">"
        "Derived per-rule analytical screening (not_a_solver_result=True). Zero-CDN.</p>"
        "</div></body></html>\n"
    )
