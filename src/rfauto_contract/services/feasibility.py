"""Deterministic pre-flight physical feasibility map & zero-CDN SVG radar report."""

from __future__ import annotations

import html
import json
import math
from typing import Any

from rfauto_contract.bounds.bode_fano import compute_bode_fano_min_gamma
from rfauto_contract.bounds.chu_harrington import compute_chu_q, compute_max_fbw
from rfauto_contract.bounds.cohn_loss import compute_cohn_il_db
from rfauto_contract.bounds.friis_noise import (
    compute_friis_nf_db,
    compute_passive_loss_noise_factor,
)
from rfauto_contract.core.units import linear_power_to_db
from rfauto_contract.reporters.design_tokens import render_theme_css

_REF_LNA_NF_DB = 1.0
_REF_LNA_GAIN_DB = 16.0
_REF_MATCH_GAMMA = 10.0 ** (-10.0 / 20.0)  # VSWR ~ 1.92 (-10 dB return loss)


def _solve_min_ka_for_fbw(target_fbw: float, *, efficiency: float = 0.9) -> float:
    """Invert McLean Q + exact RLC FBW via monotonic bisection."""
    lo, hi = 0.05, 5.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        q_chu = compute_chu_q(mid, dual_mode=False)
        fbw_mid = compute_max_fbw(
            q_chu, efficiency=efficiency, max_gamma=_REF_MATCH_GAMMA, matching_stages="none"
        )
        if fbw_mid >= target_fbw:
            hi = mid
        else:
            lo = mid
    return float(0.5 * (lo + hi))


def compute_feasibility_map(
    *,
    f_ghz: float,
    bw_frac: float,
    er: float | None = None,
    loss_budget_db: float | None = None,
    prior_points: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute a deterministic pre-flight RF feasibility map across 4 canonical bounds."""
    if not math.isfinite(f_ghz) or f_ghz <= 0.0:
        raise ValueError(f"f_ghz must be finite and > 0, got {f_ghz!r}")
    if not math.isfinite(bw_frac) or not (0.0 < bw_frac < 1.5):
        raise ValueError(f"bw_frac must be in (0, 1.5), got {bw_frac!r}")
    if er is not None and (not math.isfinite(er) or er < 1.0):
        raise ValueError(f"er must be finite and >= 1.0, got {er!r}")
    if loss_budget_db is not None and (not math.isfinite(loss_budget_db) or loss_budget_db < 0.0):
        raise ValueError(f"loss_budget_db must be finite and >= 0, got {loss_budget_db!r}")

    f0_hz = f_ghz * 1.0e9
    f_low_hz = f0_hz * (1.0 - 0.5 * bw_frac)
    f_high_hz = f0_hz * (1.0 + 0.5 * bw_frac)
    if f_low_hz <= 0.0:
        raise ValueError(f"Fractional bandwidth bw_frac={bw_frac} yields non-positive f_low.")

    # 1. Bode-Fano canonical reference load: parallel RC with normalized RC time constant = 1 / w0.
    r_ref = 50.0
    c_ref = 1.0 / (2.0 * math.pi * f0_hz * r_ref)
    gamma_min = compute_bode_fano_min_gamma(
        "parallel_rc",
        r_ohm=r_ref,
        f_low_hz=f_low_hz,
        f_high_hz=f_high_hz,
        c_f=c_ref,
    )
    rl_ceiling_db = -20.0 * math.log10(max(gamma_min, 1e-12))
    bf_score = max(0.0, min(1.0, rl_ceiling_db / 30.0))

    # 2. Chu-Harrington small-antenna bound (minimum ka needed for target bw_frac at eta=0.9).
    q_chu_half = compute_chu_q(0.5, dual_mode=False)
    max_fbw_ka05 = compute_max_fbw(
        q_chu_half, efficiency=0.9, max_gamma=_REF_MATCH_GAMMA, matching_stages="none"
    )
    min_ka_req = _solve_min_ka_for_fbw(bw_frac, efficiency=0.9)
    chu_score = max(0.0, min(1.0, 1.0 - (min_ka_req - 0.25) / 1.75))

    # 3. Cohn narrowband finite-Qu filter insertion loss (valid only for FBW <= 0.15).
    qu_ref = 200.0 if er is None else max(80.0, 260.0 / math.sqrt(er / 2.2))
    cohn_entry: dict[str, Any]
    if bw_frac <= 0.15:
        il_ord3 = compute_cohn_il_db(
            3, fbw=bw_frac, qu=qu_ref, prototype="chebyshev", ripple_db=0.1
        )
        il_ord5 = compute_cohn_il_db(
            5, fbw=bw_frac, qu=qu_ref, prototype="chebyshev", ripple_db=0.1
        )
        if loss_budget_db is not None:
            margin_db = loss_budget_db - il_ord3
            cohn_status = "PASS" if margin_db >= 0.0 else "FAIL"
            cohn_score = max(0.0, min(1.0, 0.5 + margin_db / max(loss_budget_db, 1.0)))
        else:
            margin_db = None
            cohn_status = "PASS" if il_ord3 <= 3.0 else "WARN"
            cohn_score = max(0.0, min(1.0, 1.0 - il_ord3 / 6.0))
        cohn_entry = {
            "status": cohn_status,
            "qu_assumed": round(qu_ref, 1),
            "il_order3_db": round(il_ord3, 3),
            "il_order5_db": round(il_ord5, 3),
            "loss_budget_db": loss_budget_db,
            "margin_order3_db": round(margin_db, 3) if margin_db is not None else None,
            "score": round(cohn_score, 3),
            "derived": True,
            "provenance": "bounds.cohn_filter_loss (Chebyshev 0.1 dB, FBW <= 0.15)",
        }
        pre_loss_for_friis = loss_budget_db if loss_budget_db is not None else il_ord3
    else:
        cohn_entry = {
            "status": "OUT_OF_SCOPE",
            "reason": f"bw_frac={bw_frac:.3f} > 0.15 exceeds Cohn narrowband scope.",
            "qu_assumed": round(qu_ref, 1),
            "il_order3_db": None,
            "il_order5_db": None,
            "loss_budget_db": loss_budget_db,
            "margin_order3_db": None,
            "score": 0.5,
            "derived": True,
            "provenance": "bounds.cohn_filter_loss",
        }
        pre_loss_for_friis = loss_budget_db if loss_budget_db is not None else 0.5

    # 4. Friis thermal noise floor with passive pre-loss + reference 1.0 dB LNA stage.
    f_pre = compute_passive_loss_noise_factor(pre_loss_for_friis, physical_temp_k=290.0)
    pre_nf_db = linear_power_to_db(f_pre)
    nf_floor_db = compute_friis_nf_db(
        [(pre_nf_db, -pre_loss_for_friis), (_REF_LNA_NF_DB, _REF_LNA_GAIN_DB)]
    )
    friis_score = max(0.0, min(1.0, 1.0 - (nf_floor_db - 1.0) / 6.0))

    priors_clean: list[dict[str, Any]] = []
    for pt in prior_points or []:
        if not isinstance(pt, dict):
            continue
        priors_clean.append(
            {
                "label": str(pt.get("label") or "prior"),
                "f_ghz": float(pt["f_ghz"]) if pt.get("f_ghz") is not None else None,
                "bw_frac": float(pt["bw_frac"]) if pt.get("bw_frac") is not None else None,
                "il_db": float(pt["il_db"]) if pt.get("il_db") is not None else None,
                "rl_db": float(pt["rl_db"]) if pt.get("rl_db") is not None else None,
                "physics_verified": pt.get("physics_verified"),
            }
        )

    result: dict[str, Any] = {
        "schema_version": "1.0",
        "derived": True,
        "not_a_solver_result": True,
        "inputs": {
            "f_ghz": round(f_ghz, 6),
            "bw_frac": round(bw_frac, 6),
            "f_low_ghz": round(f_low_hz / 1.0e9, 6),
            "f_high_ghz": round(f_high_hz / 1.0e9, 6),
            "er": er,
            "loss_budget_db": loss_budget_db,
        },
        "axes": {
            "bode_fano": {
                "status": "PASS" if rl_ceiling_db >= 10.0 else "WARN",
                "min_gamma": round(gamma_min, 5),
                "rl_ceiling_db": round(rl_ceiling_db, 2),
                "score": round(bf_score, 3),
                "derived": True,
                "provenance": "bounds.bode_fano_canonical (parallel RC, R=50 Ohm, RC=1/w0)",
            },
            "chu_harrington": {
                "status": "PASS" if min_ka_req <= 1.2 else "WARN",
                "max_fbw_at_ka_0p5": round(max_fbw_ka05, 4),
                "min_ka_required": round(min_ka_req, 3),
                "score": round(chu_score, 3),
                "derived": True,
                "provenance": "bounds.chu_harrington (McLean Q, eta=0.9, RL>=10 dB)",
            },
            "cohn_loss": cohn_entry,
            "friis_noise": {
                "status": "PASS" if nf_floor_db <= 4.0 else "WARN",
                "pre_loss_db": round(pre_loss_for_friis, 3),
                "ref_lna_nf_db": _REF_LNA_NF_DB,
                "system_nf_floor_db": round(nf_floor_db, 3),
                "score": round(friis_score, 3),
                "derived": True,
                "provenance": "bounds.friis_noise (T=290 K + 1.0 dB / 16 dB ref LNA)",
            },
        },
        "prior_points": priors_clean,
    }
    json.dumps(result, allow_nan=False)
    return result


def render_feasibility_html(data: dict[str, Any]) -> str:
    """Render a standalone zero-CDN dual-theme bilingual SVG radar HTML for a feasibility map."""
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

    cx, cy, radius = 270.0, 180.0, 102.0
    angles = [-math.pi / 2.0, 0.0, math.pi / 2.0, math.pi]

    def _pt(r_frac: float, angle: float) -> tuple[float, float]:
        return cx + radius * r_frac * math.cos(angle), cy + radius * r_frac * math.sin(angle)

    grid_polys: list[str] = []
    for ring in (0.25, 0.5, 0.75, 1.0):
        pts = " ".join(f"{_pt(ring, a)[0]:.1f},{_pt(ring, a)[1]:.1f}" for a in angles)
        grid_polys.append(
            f'<polygon points="{pts}" fill="none" stroke="var(--grid-major)" stroke-width="1"/>'
        )
    spokes: list[str] = []
    lbl_nodes: list[str] = []
    data_pts: list[str] = []
    dots: list[str] = []
    for (name, score, status), angle in zip(labels, angles, strict=True):
        x_end, y_end = _pt(1.0, angle)
        spokes.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x_end:.1f}" y2="{y_end:.1f}" '
            'stroke="var(--border-strong)" stroke-width="1"/>'
        )
        lx, ly = _pt(1.22, angle)
        anchor = "middle"
        y_first = ly - 4.0
        if math.cos(angle) > 0.3:
            anchor = "start"
            lx += 4.0
        elif math.cos(angle) < -0.3:
            anchor = "end"
            lx -= 4.0
        elif math.sin(angle) < -0.3:
            y_first = ly - 16.0
        else:
            y_first = ly + 6.0
        lbl_nodes.append(
            f'<text x="{lx:.1f}" y="{y_first:.1f}" text-anchor="{anchor}" '
            f'fill="var(--t1)" font-size="12" font-weight="600">'
            f'<tspan x="{lx:.1f}" dy="0">{esc(name)}</tspan>'
            f'<tspan x="{lx:.1f}" dy="15" fill="var(--t3)" font-size="11" font-weight="500">'
            f"{score * 100:.0f}% · {esc(str(status))}</tspan></text>"
        )
        dx, dy = _pt(max(0.05, min(1.0, score)), angle)
        data_pts.append(f"{dx:.1f},{dy:.1f}")
        dots.append(f'<circle cx="{dx:.1f}" cy="{dy:.1f}" r="4.5" fill="var(--int)"/>')

    radar_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 540 360" '
        'width="100%" style="max-width:540px;display:block;margin:0 auto">'
        + "".join(grid_polys)
        + "".join(spokes)
        + f'<polygon points="{" ".join(data_pts)}" fill="var(--int-soft)" '
        'stroke="var(--int)" stroke-width="2"/>'
        + "".join(dots)
        + "".join(lbl_nodes)
        + "</svg>"
    )

    inp = data["inputs"]
    cohn = axes["cohn_loss"]
    rows = [
        (
            "Bode-Fano",
            "exp_bf",
            axes["bode_fano"]["status"],
            f"RL ceiling {axes['bode_fano']['rl_ceiling_db']} dB "
            f"(|Γ|min={axes['bode_fano']['min_gamma']})",
            axes["bode_fano"]["provenance"],
        ),
        (
            "Chu-Harrington",
            "exp_chu",
            axes["chu_harrington"]["status"],
            f"min ka = {axes['chu_harrington']['min_ka_required']} "
            f"(FBW@ka=0.5: {axes['chu_harrington']['max_fbw_at_ka_0p5']})",
            axes["chu_harrington"]["provenance"],
        ),
        (
            "Cohn Loss",
            "exp_cohn",
            cohn["status"],
            (
                f"IL3={cohn['il_order3_db']} dB, IL5={cohn['il_order5_db']} dB "
                f"(Qu={cohn['qu_assumed']})"
                if cohn["il_order3_db"] is not None
                else str(cohn.get("reason", "OUT_OF_SCOPE"))
            ),
            cohn["provenance"],
        ),
        (
            "Friis Noise",
            "exp_friis",
            axes["friis_noise"]["status"],
            f"NF floor = {axes['friis_noise']['system_nf_floor_db']} dB "
            f"(pre-loss={axes['friis_noise']['pre_loss_db']} dB)",
            axes["friis_noise"]["provenance"],
        ),
    ]
    rows_html = "".join(
        f"<tr><td><strong>{esc(n)}</strong>"
        f"<div class='plain' data-i18n='{exp_k}'></div></td>"
        f"<td><code>{esc(str(st))}</code></td>"
        f"<td class='est'>{esc(val)}</td>"
        f"<td class='prov'>{esc(prov)}</td></tr>"
        for n, exp_k, st, val, prov in rows
    )

    priors = data.get("prior_points") or []
    prior_card = ""
    if priors:
        p_rows = "".join(
            f"<tr><td>{esc(str(p.get('label', 'prior')))}</td>"
            f"<td>{esc(str(p.get('f_ghz', '-')))} GHz</td>"
            f"<td>{esc(str(p.get('bw_frac', '-')))}</td>"
            f"<td>{esc(str(p.get('il_db', '-')))} dB</td>"
            f"<td>{esc(str(p.get('rl_db', '-')))} dB</td>"
            f"<td><code>{esc(str(p.get('physics_verified', '-')))}</code></td></tr>"
            for p in priors
        )
        prior_card = (
            '<div class="card"><div class="head">'
            '<h2 data-i18n="prior_t">历史先验参考点（派生数据）</h2></div>'
            '<div class="body table-scroll"><table><thead><tr>'
            "<th>Label</th><th>f0</th><th>FBW</th><th>IL</th><th>RL</th><th>Verified</th>"
            f"</tr></thead><tbody>{p_rows}</tbody></table></div></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rfauto-contract — Physical Feasibility Map</title>
<style>
{theme_css}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; padding: 20px; background: var(--canvas); color: var(--t1);
  font-family: "Inter", "Segoe UI", "PingFang SC", "Microsoft YaHei UI", system-ui, sans-serif;
}}
.wrap {{ max-width: 1120px; margin: 0 auto; display: grid; gap: 14px; min-width: 0; }}
.card {{
  background: var(--surface); border: 1px solid var(--bezel); border-radius: 8px;
  min-width: 0; overflow: hidden;
}}
.head {{
  display: flex; justify-content: space-between; align-items: center; gap: 10px;
  padding: 12px 16px; border-bottom: 1px solid var(--border); flex-wrap: wrap;
}}
.head h1, .head h2 {{ margin: 0; font-size: 15px; }}
.toolbar {{ display: flex; gap: 8px; align-items: center; }}
.body {{ padding: 14px 16px; min-width: 0; }}
.grid {{
  display: grid; grid-template-columns: minmax(0, 1.1fr) minmax(0, 1.3fr);
  gap: 16px; align-items: center;
}}
.table-scroll {{ overflow-x: auto; max-width: 100%; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.2px; }}
th, td {{
  border-bottom: 1px solid var(--border); padding: 8px 8px; text-align: left;
  vertical-align: top; overflow-wrap: anywhere;
}}
th {{ font-size: 11px; color: var(--t3); background: var(--raised); white-space: nowrap; }}
.plain {{ color: var(--t2); font-size: 11px; margin-top: 2px; line-height: 1.4; }}
.est {{ font-family: ui-monospace, Consolas, monospace; font-size: 11.5px; }}
.prov {{ color: var(--t3); font-size: 11px; }}
.btn {{
  padding: 5px 10px; border-radius: 5px; border: 1px solid var(--border-strong);
  background: var(--raised); color: var(--t1); cursor: pointer; font-size: 12px;
  white-space: nowrap;
}}
@media (max-width: 880px) {{ .grid {{ grid-template-columns: minmax(0, 1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="head">
      <h1>
        <span data-i18n="title">仿真前物理可行性雷达图</span>
        · f0={inp["f_ghz"]} GHz · FBW={inp["bw_frac"]}
      </h1>
      <div class="toolbar">
        <button class="btn" id="langBtn" onclick="toggleLang()">EN</button>
        <button class="btn" id="thBtn" onclick="toggleTheme()">Bench Dark</button>
      </div>
    </div>
    <div class="body grid">
      <div>{radar_svg}</div>
      <div class="table-scroll">
        <table>
          <thead><tr>
            <th data-i18n="th_bound">物理极限</th>
            <th data-i18n="th_status">状态</th>
            <th data-i18n="th_est">参考估算</th>
            <th data-i18n="th_prov">公式出处</th>
          </tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
        <p class="prov" data-i18n="foot_note">
          派生解析预审结果（not_a_solver_result=True），零外网 CDN 依赖。
        </p>
      </div>
    </div>
  </div>
  {prior_card}
</div>
<script>
const LANGS = {{
  zh: {{
    title: '仿真前物理可行性雷达图',
    th_bound: '物理极限', th_status: '状态', th_est: '参考估算', th_prov: '公式出处',
    prior_t: '历史先验参考点（派生数据）',
    exp_bf: '给定宽带负载下，无耗匹配网络能做到的最佳回波损耗上限。',
    exp_chu: '给定带宽与效率要求时，电小天线所需的最小电尺寸 ka 下界。',
    exp_cohn: '窄带滤波器（FBW ≤ 15%）在有限品质因数 Qu 下的最低插入损耗估算。',
    exp_friis: '前置损耗在室温热噪声下叠加参考 LNA 后的系统噪声系数底线。',
    foot_note: '派生解析预审结果（not_a_solver_result=True），零外网 CDN 依赖。',
    lang_btn: 'EN',
  }},
  en: {{
    title: 'Pre-Flight Physical Feasibility Map',
    th_bound: 'Bound', th_status: 'Status', th_est: 'Estimate', th_prov: 'Provenance',
    prior_t: 'Prior Points Overlay (Derived)',
    exp_bf: 'Best return-loss ceiling achievable by a lossless matching network over this band.',
    exp_chu: 'Minimum electrical size ka required for a small antenna to meet this bandwidth.',
    exp_cohn: 'Minimum midband insertion loss for a narrowband (FBW ≤ 15%) finite-Qu filter.',
    exp_friis: 'System noise-figure floor from passive pre-loss at 290 K plus a 1 dB ref LNA.',
    foot_note: 'Derived analytical screening (not_a_solver_result=True). Zero-CDN.',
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
