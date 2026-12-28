"""Pure-SVG chart renderers & compact JSON series extractor for interactive dashboards."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rfauto_contract.bounds.active_two_port import compute_two_port_invariants
from rfauto_contract.bounds.noise_circles import compute_noise_circle
from rfauto_contract.bounds.stability_circles import compute_stability_circles
from rfauto_contract.checks.time_domain import compute_tdr_profile
from rfauto_contract.core.enums import ComparisonOp
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.core.units import parse_db


def _safe_float(v: object, digits: int = 4) -> float | None:
    try:
        fv = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return round(fv, digits)


def render_mask_svg(
    nominal: NetworkData,
    spec: ContractSpec | None = None,
    *,
    width: int = 720,
    height: int = 240,
    include_xmlns: bool = True,
    use_css_tokens: bool = False,
) -> str:
    """Render a zero-JS static SVG plot of S-parameters and declarative dB mask boxes."""
    pad_l, pad_r, pad_t, pad_b = 52, 20, 18, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    bg_outer = "var(--raised)" if use_css_tokens else "#ffffff"
    bg_plot = "var(--plot)" if use_css_tokens else "#f8fafc"
    c_border = "var(--border-strong)" if use_css_tokens else "#cbd5e1"
    c_grid = "var(--grid-major)" if use_css_tokens else "#e2e8f0"
    c_text = "var(--t3)" if use_css_tokens else "#475569"
    c_s11 = "var(--s11)" if use_css_tokens else "#475569"
    c_s21 = "var(--s21)" if use_css_tokens else "#2563eb"
    c_fail = "var(--fail)" if use_css_tokens else "#dc2626"

    f_ghz = nominal.freq_hz / 1e9
    f_fin = f_ghz[np.isfinite(f_ghz)]
    if f_fin.size >= 1:
        f_min, f_max = float(np.min(f_fin)), float(np.max(f_fin))
    else:
        f_min, f_max = 0.0, 1.0
    f_span = max(f_max - f_min, 1e-6)
    db_min, db_max = -60.0, 5.0

    def _x(f: float) -> float:
        return pad_l + (f - f_min) / f_span * pw

    def _y(db: float) -> float:
        clamped = max(db_min, min(db_max, db))
        return pad_t + (db_max - clamped) / (db_max - db_min) * ph

    xmlns_attr = ' xmlns="http://www.w3.org/2000/svg"' if include_xmlns else ""
    elems = [
        f'<svg{xmlns_attr} width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="100%" height="100%" fill="{bg_outer}" rx="6"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" '
        f'fill="{bg_plot}" stroke="{c_border}"/>',
    ]

    for g_db in (-60, -40, -20, -10, 0):
        yy = _y(float(g_db))
        elems.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{pad_l + pw}" y2="{yy:.1f}" '
            f'stroke="{c_grid}" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 6}" y="{yy + 4:.1f}" font-size="10" '
            f'text-anchor="end" fill="{c_text}">{g_db}</text>'
        )

    if spec is not None:
        for rule in spec.specs:
            if rule.metric != "s_db":
                continue
            try:
                fl, fh = rule.band_hz
                lim = parse_db(rule.limit)
            except ValueError:
                continue
            x1 = _x(max(f_min, fl / 1e9))
            x2 = _x(min(f_max, fh / 1e9))
            if x2 <= x1:
                continue
            if rule.op in (ComparisonOp.LE, ComparisonOp.LT):
                y1, y2 = _y(db_max), _y(lim)
            else:
                y1, y2 = _y(lim), _y(db_min)
            elems.append(
                f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{x2 - x1:.1f}" '
                f'height="{max(y2 - y1, 1.0):.1f}" fill="{c_fail}" fill-opacity="0.16" '
                f'stroke="{c_fail}" stroke-width="0.8"/>'
            )

    traces: list[tuple[int, int, str]] = [(0, 0, c_s11)]
    if nominal.n_ports >= 2:
        traces.append((1, 0, c_s21))
    for i, j, color in traces:
        mag_db = 20.0 * np.log10(np.maximum(np.abs(nominal.s[:, i, j]), 1e-15))
        pts = " ".join(
            f"{_x(float(fg)):.1f},{_y(float(db)):.1f}"
            for fg, db in zip(f_ghz, mag_db, strict=False)
            if math.isfinite(float(fg)) and math.isfinite(float(db))
        )
        if pts:
            elems.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{pts}"/>'
            )

    elems.append(
        f'<text x="{pad_l}" y="{height - 10}" font-size="10" fill="{c_text}">'
        f"{f_min:.2f} GHz</text>"
        f'<text x="{pad_l + pw}" y="{height - 10}" font-size="10" text-anchor="end" '
        f'fill="{c_text}">{f_max:.2f} GHz</text>'
    )
    elems.append("</svg>")
    return "".join(elems)


def render_smith_svg(
    nominal: NetworkData,
    *,
    size: int = 240,
    include_xmlns: bool = True,
    use_css_tokens: bool = False,
) -> str:
    """Render a zero-JS pure-SVG Smith Chart with S11 trace, VSWR=2 circle & optional Gamma_opt."""
    cx = size / 2.0
    cy = size / 2.0
    rad = size * 0.42
    bg_outer = "var(--raised)" if use_css_tokens else "#ffffff"
    bg_plot = "var(--plot)" if use_css_tokens else "#f8fafc"
    c_border = "var(--border-strong)" if use_css_tokens else "#334155"
    c_grid = "var(--grid-major)" if use_css_tokens else "#e2e8f0"
    c_axis = "var(--border-strong)" if use_css_tokens else "#cbd5e1"
    c_vswr = "var(--copper)" if use_css_tokens else "#f59e0b"
    c_s11 = "var(--s11)" if use_css_tokens else "#2563eb"
    c_noise = "var(--pass)" if use_css_tokens else "#16a34a"
    c_text = "var(--t3)" if use_css_tokens else "#475569"

    def _px(g: complex) -> tuple[float, float]:
        return cx + g.real * rad, cy - g.imag * rad

    xmlns_attr = ' xmlns="http://www.w3.org/2000/svg"' if include_xmlns else ""
    elems = [
        f'<svg{xmlns_attr} width="{size}" height="{size}" viewBox="0 0 {size} {size}">',
        f'<rect x="0" y="0" width="100%" height="100%" fill="{bg_outer}" rx="6"/>',
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" '
        f'fill="{bg_plot}" stroke="{c_border}" stroke-width="1.3"/>',
        f'<line x1="{cx - rad:.1f}" y1="{cy:.1f}" x2="{cx + rad:.1f}" y2="{cy:.1f}" '
        f'stroke="{c_axis}" stroke-width="0.9"/>',
    ]
    for r_val in (0.2, 0.5, 1.0, 2.0, 5.0):
        ccx = cx + (r_val / (1.0 + r_val)) * rad
        cr = (1.0 / (1.0 + r_val)) * rad
        elems.append(
            f'<circle cx="{ccx:.1f}" cy="{cy:.1f}" r="{cr:.1f}" '
            f'fill="none" stroke="{c_grid}" stroke-width="0.8"/>'
        )
    elems.append(
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad / 3.0:.1f}" '
        f'fill="none" stroke="{c_vswr}" stroke-width="0.9" stroke-dasharray="3,2"/>'
    )
    pts_list: list[str] = []
    for g in nominal.s[:, 0, 0]:
        gm = complex(g)
        if not (math.isfinite(gm.real) and math.isfinite(gm.imag)):
            continue
        if abs(gm) > 1.05:
            gm = gm / abs(gm) * 1.05
        px, py = _px(gm)
        pts_list.append(f"{px:.1f},{py:.1f}")
    if pts_list:
        elems.append(
            f'<polyline fill="none" stroke="{c_s11}" stroke-width="1.8" '
            f'points="{" ".join(pts_list)}"/>'
        )
    if nominal.noise is not None:
        g_pts = []
        for g in nominal.noise.gamma_opt:
            gm = complex(g)
            if math.isfinite(gm.real) and math.isfinite(gm.imag) and abs(gm) <= 1.0:
                px, py = _px(gm)
                g_pts.append(f"{px:.1f},{py:.1f}")
        if g_pts:
            elems.append(
                f'<polyline fill="none" stroke="{c_noise}" stroke-width="1.4" '
                f'stroke-dasharray="2,2" points="{" ".join(g_pts)}"/>'
            )
    elems.append(
        f'<text x="{cx:.1f}" y="{size - 8}" font-size="10" text-anchor="middle" '
        f'fill="{c_text}">Smith Chart (S11, VSWR=2)</text>'
    )
    elems.append("</svg>")
    return "".join(elems)


def render_tdr_svg(
    nominal: NetworkData,
    *,
    width: int = 440,
    height: int = 240,
    z_ref: float = 50.0,
    include_xmlns: bool = True,
    use_css_tokens: bool = False,
) -> str:
    """Render a zero-JS pure-SVG TDR step impedance Z(t) profile."""
    bg_outer = "var(--raised)" if use_css_tokens else "#ffffff"
    bg_plot = "var(--plot)" if use_css_tokens else "#f8fafc"
    c_border = "var(--border-strong)" if use_css_tokens else "#cbd5e1"
    c_ref = "var(--copper)" if use_css_tokens else "#f59e0b"
    c_ref_txt = "var(--copper)" if use_css_tokens else "#b45309"
    c_trace = "var(--s31)" if use_css_tokens else "#0f766e"
    c_text = "var(--t3)" if use_css_tokens else "#475569"

    xmlns_attr = ' xmlns="http://www.w3.org/2000/svg"' if include_xmlns else ""
    if nominal.n_freqs < 8 or not nominal.is_finite or not nominal.is_freq_strictly_ascending:
        return (
            f'<svg{xmlns_attr} width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
            f'<rect width="100%" height="100%" fill="{bg_plot}" rx="6"/>'
            f'<text x="{width/2:.0f}" y="{height/2:.0f}" font-size="11" '
            f'text-anchor="middle" fill="{c_text}">TDR unavailable (&lt;8 pts)</text></svg>'
        )
    prof = compute_tdr_profile(nominal, port=1, z_ref=z_ref)
    t_ps = prof.time_s * 1e12
    t_hi = max(float(t_ps[-1]) * 0.5, 200.0)
    mask = (t_ps >= -0.1 * t_hi) & (t_ps <= t_hi)
    tv = t_ps[mask]
    zv = np.clip(prof.z_ohm[mask], 0.0, 200.0)
    if tv.size < 2:
        tv = t_ps
        zv = np.clip(prof.z_ohm, 0.0, 200.0)

    pad_l, pad_r, pad_t, pad_b = 46, 16, 18, 32
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    t_lo, t_max = float(tv[0]), max(float(tv[-1]), float(tv[0]) + 1.0)
    z_lo, z_hi = max(0.0, min(20.0, float(np.min(zv)) - 5.0)), max(
        100.0, min(200.0, float(np.max(zv)) + 5.0)
    )

    def _x(t: float) -> float:
        return pad_l + (t - t_lo) / (t_max - t_lo) * pw

    def _y(z: float) -> float:
        return pad_t + (z_hi - z) / max(z_hi - z_lo, 1.0) * ph

    elems = [
        f'<svg{xmlns_attr} width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="100%" height="100%" fill="{bg_outer}" rx="6"/>',
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" '
        f'fill="{bg_plot}" stroke="{c_border}"/>',
        f'<line x1="{pad_l}" y1="{_y(z_ref):.1f}" x2="{pad_l + pw}" y2="{_y(z_ref):.1f}" '
        f'stroke="{c_ref}" stroke-dasharray="4,3" stroke-width="1"/>',
        f'<text x="{pad_l - 6}" y="{_y(z_ref) + 4:.1f}" font-size="10" '
        f'text-anchor="end" fill="{c_ref_txt}">{z_ref:.0f}Ω</text>',
    ]
    pts = " ".join(
        f"{_x(float(tt)):.1f},{_y(float(zz)):.1f}"
        for tt, zz in zip(tv, zv, strict=False)
    )
    elems.append(f'<polyline fill="none" stroke="{c_trace}" stroke-width="1.8" points="{pts}"/>')
    elems.append(
        f'<text x="{pad_l + pw / 2:.1f}" y="{height - 10}" font-size="10" '
        f'text-anchor="middle" fill="{c_text}">TDR Impedance Z(t) [ps]</text>'
    )
    elems.append("</svg>")
    return "".join(elems)


def extract_interactive_chart_data(
    nominal: NetworkData,
    spec: ContractSpec | None = None,
    *,
    max_points: int = 300,
    z_ref: float = 50.0,
) -> dict[str, Any]:
    """Emit compact JSON-serializable series for interactive Bode/Smith/TDR hover charts."""
    n = nominal.n_freqs
    idx = np.linspace(0, n - 1, min(n, max_points), dtype=int) if n > max_points else np.arange(n)
    f_ghz = [_safe_float(x / 1e9, 5) for x in nominal.freq_hz[idx]]
    s11_arr = nominal.s[idx, 0, 0]
    s11_db = [_safe_float(20.0 * np.log10(max(abs(c), 1e-15)), 3) for c in s11_arr]
    s11_re = [_safe_float(c.real, 4) for c in s11_arr]
    s11_im = [_safe_float(c.imag, 4) for c in s11_arr]

    series: dict[str, Any] = {
        "n_ports": nominal.n_ports,
        "z_ref": _safe_float(z_ref, 4),
        "freq_ghz": f_ghz,
        "s11_db": s11_db,
        "s11_re": s11_re,
        "s11_im": s11_im,
    }
    if nominal.n_ports >= 2:
        s21_arr = nominal.s[idx, 1, 0]
        series["s21_db"] = [_safe_float(20.0 * np.log10(max(abs(c), 1e-15)), 3) for c in s21_arr]

    # Rich per-pair traces for arbitrary S_ij switching (mag, phase, group delay, VSWR).
    from rfauto_contract.core.ports import detect_input_port, select_dominant_transmission_pair

    n_p = nominal.n_ports
    p_in = detect_input_port(nominal)
    dom_out, dom_in = select_dominant_transmission_pair(nominal, p_in)
    series["input_port"] = p_in + 1
    series["dominant_pair"] = f"S{dom_out + 1}{dom_in + 1}"
    if nominal.port_names:
        series["port_labels"] = list(nominal.port_names)

    pair_list: list[tuple[int, int]] = []
    if n_p <= 4:
        for i in range(n_p):
            for j in range(n_p):
                pair_list.append((i, j))
    else:
        # Preserve ALL diagonal reflections (including Port 5+) + highest-energy tx channels.
        for i in range(n_p):
            pair_list.append((i, i))
        off_scored: list[tuple[float, int, int]] = []
        for i in range(n_p):
            for j in range(n_p):
                if i == j:
                    continue
                energy = float(np.mean(np.abs(nominal.s[idx, i, j]) ** 2))
                off_scored.append((energy, i, j))
        off_scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        budget = max(12, n_p)
        chosen_off = [(i, j) for _, i, j in off_scored[:budget]]
        if (dom_out, dom_in) != (dom_in, dom_in) and (dom_out, dom_in) not in chosen_off:
            chosen_off.insert(0, (dom_out, dom_in))
        pair_list.extend(chosen_off)

    f_sub = nominal.freq_hz[idx]
    pairs_map: dict[str, dict[str, Any]] = {}
    for i, j in pair_list:
        label = f"S{i + 1}{j + 1}"
        col = nominal.s[idx, i, j]
        mag = np.maximum(np.abs(col), 1e-15)
        if np.all(np.isfinite(col)) and np.all(np.isfinite(f_sub)) and f_sub.size >= 2:
            phase_rad = np.unwrap(np.angle(col))
            with np.errstate(divide="ignore", invalid="ignore"):
                gd_ns = -np.gradient(phase_rad, 2.0 * np.pi * f_sub) * 1e9
            gd_vals: list[float | None] = [
                _safe_float(float(np.clip(g, -200.0, 200.0)), 3) if np.isfinite(g) else 0.0
                for g in gd_ns
            ]
        else:
            gd_vals = [0.0 if np.isfinite(c) else None for c in col]
        entry: dict[str, Any] = {
            "mag_db": [_safe_float(20.0 * np.log10(m), 3) for m in mag],
            "phase_deg": [_safe_float(np.rad2deg(np.angle(c)), 2) for c in col],
            "gd_ns": gd_vals,
            "re": [_safe_float(c.real, 4) for c in col],
            "im": [_safe_float(c.imag, 4) for c in col],
        }
        if i == j:
            g_abs = np.minimum(np.abs(col), 0.995)
            vswr = (1.0 + g_abs) / (1.0 - g_abs)
            entry["vswr"] = [
                _safe_float(min(float(v), 50.0), 3) if np.isfinite(v) else None for v in vswr
            ]
        pairs_map[label] = entry
    series["pairs"] = pairs_map
    series["pair_names"] = list(pairs_map.keys())

    # Mixed-mode traces for 4/8/12-port networks: declared device.differential_pairs when
    # available, else sequential pairs (1,2),(3,4),...; computed after 50 Ohm renorm.
    mm_pairs: list[tuple[int, int]] | None = None
    if spec is not None and spec.device.differential_pairs:
        mm_pairs = [(int(p[0]), int(p[1])) for p in spec.device.differential_pairs]
    elif n_p >= 4 and n_p % 2 == 0:
        mm_pairs = [(2 * k + 1, 2 * k + 2) for k in range(n_p // 2)]
    if mm_pairs is not None and len(mm_pairs) >= 2 and nominal.is_finite:
        from rfauto_contract.checks.mask_assertions import compute_mixed_mode_s
        from rfauto_contract.core.renorm import needs_renormalization, renormalize_network

        try:
            mm_net = (
                renormalize_network(nominal, z_ref=50.0)
                if needs_renormalization(nominal.z0_matrix(), 50.0)
                else nominal
            )
            mm = compute_mixed_mode_s(mm_net.s[idx], mm_pairs)
        except (ValueError, np.linalg.LinAlgError):
            mm = None
        if mm is not None:
            k_p = len(mm_pairs)

            def _mm_db(col: np.ndarray) -> list[float | None]:
                return [_safe_float(20.0 * np.log10(max(abs(c), 1e-15)), 3) for c in col]

            series["mixed_mode"] = {
                "n_pairs": k_p,
                "pairs": [list(p) for p in mm_pairs],
                "sdd11_db": _mm_db(mm[:, 0, 0]),
                "sdd21_db": _mm_db(mm[:, 1, 0]),
                "sdd22_db": _mm_db(mm[:, 1, 1]),
                # Scd21 = common-mode out at pair 2 / differential in at pair 1.
                "scd21_db": _mm_db(mm[:, k_p + 1, 0]),
            }

    if nominal.noise is not None:
        series["gamma_opt_re"] = [_safe_float(c.real, 4) for c in nominal.noise.gamma_opt]
        series["gamma_opt_im"] = [_safe_float(c.imag, 4) for c in nominal.noise.gamma_opt]
        series["nfmin_db"] = [_safe_float(v, 3) for v in nominal.noise.nfmin_db]
        series["noise"] = {
            "freq_ghz": [_safe_float(x / 1e9, 5) for x in nominal.noise.freq_hz],
            "fmin_db": series["nfmin_db"],
            "g_opt_re": series["gamma_opt_re"],
            "g_opt_im": series["gamma_opt_im"],
        }

    # Exact 2-port stability invariants (Edwards-Sinsky mu/mu', K, MSG, MAG, Mason U)
    # and Smith Chart stability + constant-NF circles.
    if n_p == 2 and nominal.is_finite:
        s_sub = nominal.s[idx]
        inv = compute_two_port_invariants(s_sub)
        stab = compute_stability_circles(s_sub)
        c_s_arr = np.asarray(stab["c_s"], dtype=np.complex128)
        r_s_arr = np.asarray(stab["r_s"], dtype=np.float64)
        c_l_arr = np.asarray(stab["c_l"], dtype=np.complex128)
        r_l_arr = np.asarray(stab["r_l"], dtype=np.float64)

        def _cap_r(val: float) -> float | None:
            if not math.isfinite(val) or val < 0.0 or val > 50.0:
                return None
            return round(float(val), 4)

        def _cap_c(val: float) -> float | None:
            if not math.isfinite(val) or abs(val) > 50.0:
                return None
            return round(float(val), 4)

        series["two_port"] = {
            "k": [_safe_float(v, 3) for v in inv["k"]],
            "mu": [_safe_float(v, 3) for v in inv["mu"]],
            "mu_prime": [_safe_float(v, 3) for v in stab["mu_prime"]],
            "msg_db": [_safe_float(v, 2) for v in inv["msg_db"]],
            "mag_db": [_safe_float(v, 2) for v in inv["mag_db"]],
            "mason_u_db": [_safe_float(v, 2) for v in inv["mason_u_db"]],
            "stability_circles": {
                "cs_re": [_cap_c(float(c.real)) for c in c_s_arr],
                "cs_im": [_cap_c(float(c.imag)) for c in c_s_arr],
                "rs": [_cap_r(float(r)) for r in r_s_arr],
                "cl_re": [_cap_c(float(c.real)) for c in c_l_arr],
                "cl_im": [_cap_c(float(c.imag)) for c in c_l_arr],
                "rl": [_cap_r(float(r)) for r in r_l_arr],
                "s11_mag": [_safe_float(abs(c), 4) for c in s_sub[:, 0, 0]],
                "s22_mag": [_safe_float(abs(c), 4) for c in s_sub[:, 1, 1]],
            },
        }
        if (
            nominal.noise is not None
            and nominal.noise.nfmin_db.size > 0
            and not nominal.noise.integrity_issues()
        ):
            nf_obj = nominal.noise
            nf_f = nf_obj.freq_hz
            # Nearest-neighbour guard: never draw a circle from a noise point farther than
            # half the local noise grid spacing (or 1% of f for a single-point block).
            nf_steps = np.diff(nf_f) if nf_f.size > 1 else np.empty(0)
            nf_circles: list[list[dict[str, float | None]]] = []
            for f_hz in f_sub:
                ni = int(np.argmin(np.abs(nf_f - f_hz)))
                if nf_steps.size:
                    left = float(nf_steps[ni - 1]) if ni > 0 else float(nf_steps[0])
                    right = float(nf_steps[ni]) if ni < nf_steps.size else float(nf_steps[-1])
                    max_gap = 0.5 * max(left, right) * (1.0 + 1e-9)
                else:
                    max_gap = 0.01 * max(abs(float(f_hz)), 1.0)
                if abs(float(nf_f[ni]) - float(f_hz)) > max_gap:
                    nf_circles.append([])
                    continue
                fmin_val = float(nf_obj.nfmin_db[ni])
                gopt_val = complex(nf_obj.gamma_opt[ni])
                rn_val = float(nf_obj.rn_ohm[ni])
                rings: list[dict[str, float | None]] = []
                for delta_db in (0.2, 0.5, 1.0):
                    try:
                        cf, rf = compute_noise_circle(
                            fmin_val,
                            gopt_val,
                            rn_val,
                            fmin_val + delta_db,
                            z0_ohm=nf_obj.z0_ohm,
                        )
                        rings.append(
                            {
                                "delta_db": delta_db,
                                "cf_re": _cap_c(float(cf.real)),
                                "cf_im": _cap_c(float(cf.imag)),
                                "rf": _cap_r(float(rf)),
                            }
                        )
                    except ValueError:
                        continue
                nf_circles.append(rings)
            series["noise_circles"] = nf_circles

    if 1 <= n_p <= 4 and nominal.is_finite:
        m_step = max(1, math.ceil(n / 56))
        m_idx = np.arange(0, n, m_step, dtype=int)
        if m_idx[-1] != n - 1:
            m_idx = np.append(m_idx, n - 1)
        m_cells: list[list[list[float | None]]] = []
        for i in range(n_p):
            row: list[list[float | None]] = []
            for j in range(n_p):
                mag_arr = 20.0 * np.log10(np.maximum(np.abs(nominal.s[m_idx, i, j]), 1e-12))
                row.append([_safe_float(v, 2) for v in mag_arr])
            m_cells.append(row)
        series["matrix_grid"] = {
            "n_ports": n_p,
            "freq_ghz": [_safe_float(x / 1e9, 4) for x in nominal.freq_hz[m_idx]],
            "cells": m_cells,
        }

    masks: list[dict[str, Any]] = []
    if spec is not None:
        for r in spec.specs:
            if r.metric == "s_db":
                try:
                    fl, fh = r.band_hz
                    masks.append(
                        {
                            "id": r.id,
                            "pair": f"S{r.port_out}{r.port_in}",
                            "f_lo": fl / 1e9,
                            "f_hi": fh / 1e9,
                            "op": r.op.value,
                            "limit_db": parse_db(r.limit),
                        }
                    )
                except ValueError:
                    continue
    series["masks"] = masks

    if n >= 8 and nominal.is_finite and nominal.is_freq_strictly_ascending:
        prof = compute_tdr_profile(nominal, port=1, z_ref=z_ref)
        t_ps = prof.time_s * 1e12
        t_hi = max(float(t_ps[-1]) * 0.5, 200.0)
        m = (t_ps >= -0.1 * t_hi) & (t_ps <= t_hi)
        tv = t_ps[m]
        zv = np.clip(prof.z_ohm[m], 0.0, 200.0)
        if tv.size > 200:
            sel = np.linspace(0, tv.size - 1, 200, dtype=int)
            tv, zv = tv[sel], zv[sel]
        series["tdr_ps"] = [_safe_float(x, 2) for x in tv]
        series["tdr_z_ohm"] = [_safe_float(x, 2) for x in zv]
    return series
