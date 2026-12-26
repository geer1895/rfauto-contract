"""Exact closed-form L-section impedance matching synthesis (Pozar 4th Ed., §5.2)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rfauto_contract.core.models import NetworkData


def _sf(val: float, digits: int = 4) -> float | None:
    if not math.isfinite(val):
        return None
    return round(float(val), digits)


def _gamma_from_z(z: complex, z0: float) -> complex:
    den = z + z0
    if abs(den) <= 1e-15:
        return complex(1.0, 0.0)
    return (z - z0) / den


def _component_from_reactance(x_ohm: float, w: float) -> dict[str, Any]:
    if x_ohm >= 0.0:
        l_nh = (x_ohm / max(w, 1e-15)) * 1e9
        return {
            "kind": "L",
            "value": _sf(l_nh, 6),
            "unit": "nH",
            "reactance_ohm": _sf(x_ohm, 3),
            "label": f"L = {l_nh:.3g} nH",
        }
    c_pf = (-1.0 / (max(w, 1e-15) * x_ohm)) * 1e12
    return {
        "kind": "C",
        "value": _sf(c_pf, 6),
        "unit": "pF",
        "reactance_ohm": _sf(x_ohm, 3),
        "label": f"C = {c_pf:.3g} pF",
    }


def _component_from_susceptance(b_s: float, w: float) -> dict[str, Any]:
    if b_s >= 0.0:
        c_pf = (b_s / max(w, 1e-15)) * 1e12
        return {
            "kind": "C",
            "value": _sf(c_pf, 6),
            "unit": "pF",
            "susceptance_ms": _sf(b_s * 1e3, 3),
            "label": f"C = {c_pf:.3g} pF",
        }
    l_nh = (-1.0 / (max(w, 1e-15) * b_s)) * 1e9
    return {
        "kind": "L",
        "value": _sf(l_nh, 6),
        "unit": "nH",
        "susceptance_ms": _sf(b_s * 1e3, 3),
        "label": f"L = {l_nh:.3g} nH",
    }


def _elem_reactance_at_w(comp: dict[str, Any], w: float) -> float:
    if comp["kind"] == "L":
        return float(w * float(comp["value"]) * 1e-9)
    c_f = max(float(comp["value"]) * 1e-12, 1e-18)
    return float(-1.0 / (max(w, 1e-15) * c_f))


def _elem_susceptance_at_w(comp: dict[str, Any], w: float) -> float:
    if comp["kind"] == "C":
        return float(w * float(comp["value"]) * 1e-12)
    l_h = max(float(comp["value"]) * 1e-9, 1e-18)
    return float(-1.0 / (max(w, 1e-15) * l_h))


def _arc_points_shunt_then_series(
    z_l: complex, b_s: float, x_ohm: float, z0: float, n_pts: int = 18
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    y_l = 1.0 / z_l
    arc1: list[dict[str, float]] = []
    for t in np.linspace(0.0, 1.0, n_pts):
        y_step = y_l + 1j * (b_s * float(t))
        g = _gamma_from_z(1.0 / y_step, z0)
        arc1.append({"re": round(float(g.real), 4), "im": round(float(g.imag), 4)})
    z_mid = 1.0 / (y_l + 1j * b_s)
    arc2: list[dict[str, float]] = []
    for t in np.linspace(0.0, 1.0, n_pts):
        z_step = z_mid + 1j * (x_ohm * float(t))
        g = _gamma_from_z(z_step, z0)
        arc2.append({"re": round(float(g.real), 4), "im": round(float(g.imag), 4)})
    return arc1, arc2


def _arc_points_series_then_shunt(
    z_l: complex, x_ohm: float, b_s: float, z0: float, n_pts: int = 18
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    arc1: list[dict[str, float]] = []
    for t in np.linspace(0.0, 1.0, n_pts):
        z_step = z_l + 1j * (x_ohm * float(t))
        g = _gamma_from_z(z_step, z0)
        arc1.append({"re": round(float(g.real), 4), "im": round(float(g.imag), 4)})
    y_mid = 1.0 / (z_l + 1j * x_ohm)
    arc2: list[dict[str, float]] = []
    for t in np.linspace(0.0, 1.0, n_pts):
        y_step = y_mid + 1j * (b_s * float(t))
        g = _gamma_from_z(1.0 / y_step, z0)
        arc2.append({"re": round(float(g.real), 4), "im": round(float(g.imag), 4)})
    return arc1, arc2


def _bandwidth_10db_ghz(freqs_ghz: list[float], s11_after: list[float], f0_ghz: float) -> float:
    if not freqs_ghz or len(freqs_ghz) != len(s11_after):
        return 0.0
    below = [i for i, v in enumerate(s11_after) if v <= -10.0]
    if not below:
        return 0.0
    # Find contiguous block containing closest point to f0_ghz
    center_i = min(range(len(freqs_ghz)), key=lambda i: abs(freqs_ghz[i] - f0_ghz))
    if s11_after[center_i] > -10.0:
        return 0.0
    lo = center_i
    while lo > 0 and s11_after[lo - 1] <= -10.0:
        lo -= 1
    hi = center_i
    while hi < len(s11_after) - 1 and s11_after[hi + 1] <= -10.0:
        hi += 1
    return float(max(0.0, freqs_ghz[hi] - freqs_ghz[lo]))


def synthesize_l_match(
    net: NetworkData,
    *,
    freq_hz: float | None = None,
    z0_ohm: float = 50.0,
    port: int = 1,
) -> dict[str, Any]:
    """Synthesize exact closed-form 2-element L-section matching networks (Pozar §5.2)."""
    if z0_ohm <= 0.0 or not math.isfinite(z0_ohm):
        return {
            "feasible": False,
            "reason": "Reference impedance z0_ohm must be positive and finite.",
        }
    if not net.is_finite or net.n_freqs < 1:
        return {"feasible": False, "reason": "Network data contains non-finite values."}
    if port < 1 or port > net.n_ports:
        return {
            "feasible": False,
            "error": f"port={port} out of range [1, {net.n_ports}].",
            "reason": f"port={port} out of range [1, {net.n_ports}].",
        }
    from rfauto_contract.core.renorm import needs_renormalization, renormalize_network

    if needs_renormalization(net.z0_matrix(), z0_ohm):
        try:
            net = renormalize_network(net, z_ref=z0_ohm)
        except ValueError as exc:
            return {"feasible": False, "reason": f"Renormalization failed: {exc}"}
    p = port - 1
    s_col = net.s[:, p, p]
    if freq_hz is None:
        # Pick midpoint frequency so the broadband sweep reveals both sides cleanly.
        idx0 = net.n_freqs // 2
    else:
        idx0 = int(np.argmin(np.abs(net.freq_hz - float(freq_hz))))

    f0_hz = float(net.freq_hz[idx0])
    w0 = 2.0 * math.pi * f0_hz
    gamma_l = complex(s_col[idx0])
    if abs(gamma_l) >= 0.999:
        return {
            "feasible": False,
            "reason": (
                f"Load at {f0_hz / 1e9:.3g} GHz is near total reflection "
                f"(|Gamma| = {abs(gamma_l):.4f} >= 0.999)."
            ),
            "freq_ghz": _sf(f0_hz / 1e9, 4),
        }

    z_l = z0_ohm * (1.0 + gamma_l) / (1.0 - gamma_l)
    r_l = float(z_l.real)
    x_l = float(z_l.imag)
    if r_l <= 1e-6:
        return {
            "feasible": False,
            "reason": f"Non-positive real load impedance Re(Z_L) = {r_l:.4g} Ohm at f0.",
            "freq_ghz": _sf(f0_hz / 1e9, 4),
        }

    # Downsampled frequency sweep for broadband before/after |S11| comparison
    n = net.n_freqs
    sweep_idx = np.linspace(0, n - 1, min(n, 160), dtype=int)
    freqs_sweep = [float(net.freq_hz[i]) for i in sweep_idx]
    freqs_ghz = [round(f / 1e9, 5) for f in freqs_sweep]
    g_sweep = s_col[sweep_idx]
    s11_before_db = [
        round(float(20.0 * math.log10(max(abs(complex(g)), 1e-12))), 3) for g in g_sweep
    ]
    z_sweep = [
        z0_ohm * (1.0 + complex(g)) / (1.0 - complex(g)) if abs(1.0 - complex(g)) > 1e-9 else None
        for g in g_sweep
    ]
    s11_before_f0 = float(20.0 * math.log10(max(abs(gamma_l), 1e-12)))

    raw_solutions: list[dict[str, Any]] = []
    if abs(r_l - z0_ohm) < 1e-4:
        x_ser = -x_l
        comp_s = _component_from_reactance(x_ser, w0)
        q_val = abs(x_ser) / max(z0_ohm, 1e-9)
        arc1 = [
            {
                "re": round(float(_gamma_from_z(z_l + 1j * x_ser * float(t), z0_ohm).real), 4),
                "im": round(float(_gamma_from_z(z_l + 1j * x_ser * float(t), z0_ohm).imag), 4),
            }
            for t in np.linspace(0.0, 1.0, 18)
        ]
        s11_after = []
        for f_hz, zf in zip(freqs_sweep, z_sweep, strict=False):
            if zf is None:
                s11_after.append(0.0)
                continue
            z_in = zf + 1j * _elem_reactance_at_w(comp_s, 2.0 * math.pi * f_hz)
            s11_after.append(
                round(float(20.0 * math.log10(max(abs(_gamma_from_z(z_in, z0_ohm)), 1e-6))), 3)
            )
        z_in_0 = z_l + 1j * _elem_reactance_at_w(comp_s, w0)
        s11_after_f0 = float(20.0 * math.log10(max(abs(_gamma_from_z(z_in_0, z0_ohm)), 1e-6)))
        raw_solutions.append(
            {
                "id": "series_cancel",
                "topology": "series_only",
                "topology_label_zh": "单串联电抗抵消",
                "topology_label_en": "Series Reactance Cancel",
                "filter_kind": "lowpass" if comp_s["kind"] == "L" else "highpass",
                "loaded_q": _sf(q_val, 3),
                "shunt_at_load": None,
                "series_elem": comp_s,
                "shunt_at_source": None,
                "arc1": arc1,
                "arc2": [],
                "s11_before_db_at_f0": _sf(s11_before_f0, 2),
                "s11_after_db_at_f0": _sf(s11_after_f0, 2),
                "bw_10db_ghz": _sf(_bandwidth_10db_ghz(freqs_ghz, s11_after, f0_hz / 1e9), 4),
                "s11_after_db": s11_after,
            }
        )
    elif r_l > z0_ohm:
        # Case A (Pozar §5.2): Shunt susceptance B in parallel with load, then series reactance X.
        rad_term = max(0.0, (r_l / z0_ohm) * (r_l**2 + x_l**2 - z0_ohm * r_l))
        denom = r_l**2 + x_l**2
        for idx_root, sgn in enumerate((1.0, -1.0)):
            b_val = (x_l + sgn * math.sqrt(rad_term)) / denom
            y_mid = (1.0 / z_l) + 1j * b_val
            z_mid = 1.0 / y_mid
            x_val = -float(z_mid.imag)
            comp_b = _component_from_susceptance(b_val, w0)
            comp_x = _component_from_reactance(x_val, w0)
            q_val = math.sqrt(max(0.0, r_l / z0_ohm - 1.0))
            kind = (
                "lowpass"
                if comp_b["kind"] == "C" and comp_x["kind"] == "L"
                else "highpass"
                if comp_b["kind"] == "L" and comp_x["kind"] == "C"
                else "bandpass"
            )
            arc1, arc2 = _arc_points_shunt_then_series(z_l, b_val, x_val, z0_ohm)
            s11_after = []
            for f_hz, zf in zip(freqs_sweep, z_sweep, strict=False):
                if zf is None or abs(zf) <= 1e-12:
                    s11_after.append(0.0)
                    continue
                wf = 2.0 * math.pi * f_hz
                yf = (1.0 / zf) + 1j * _elem_susceptance_at_w(comp_b, wf)
                if abs(yf) <= 1e-12:
                    s11_after.append(0.0)
                    continue
                z_in = (1.0 / yf) + 1j * _elem_reactance_at_w(comp_x, wf)
                s11_after.append(
                    round(float(20.0 * math.log10(max(abs(_gamma_from_z(z_in, z0_ohm)), 1e-6))), 3)
                )
            yf0 = (1.0 / z_l) + 1j * _elem_susceptance_at_w(comp_b, w0)
            z_in_0 = (1.0 / yf0) + 1j * _elem_reactance_at_w(comp_x, w0)
            s11_after_f0 = float(20.0 * math.log10(max(abs(_gamma_from_z(z_in_0, z0_ohm)), 1e-6)))
            raw_solutions.append(
                {
                    "id": f"case_a_{idx_root + 1}",
                    "topology": "shunt_load_series_src",
                    "topology_label_zh": "负载端并联 → 源端串联",
                    "topology_label_en": "Shunt at Load → Series at Source",
                    "filter_kind": kind,
                    "loaded_q": _sf(q_val, 3),
                    "shunt_at_load": comp_b,
                    "series_elem": comp_x,
                    "shunt_at_source": None,
                    "arc1": arc1,
                    "arc2": arc2,
                    "s11_before_db_at_f0": _sf(s11_before_f0, 2),
                    "s11_after_db_at_f0": _sf(s11_after_f0, 2),
                    "bw_10db_ghz": _sf(_bandwidth_10db_ghz(freqs_ghz, s11_after, f0_hz / 1e9), 4),
                    "s11_after_db": s11_after,
                }
            )
    else:
        # Case B (Pozar §5.2): Series reactance X at load, then shunt susceptance B at source.
        rad_term = max(0.0, r_l * (z0_ohm - r_l))
        for idx_root, sgn in enumerate((1.0, -1.0)):
            x_val = sgn * math.sqrt(rad_term) - x_l
            z_mid = z_l + 1j * x_val
            y_mid = 1.0 / z_mid
            b_val = -float(y_mid.imag)
            comp_x = _component_from_reactance(x_val, w0)
            comp_b = _component_from_susceptance(b_val, w0)
            q_val = math.sqrt(max(0.0, z0_ohm / r_l - 1.0))
            kind = (
                "lowpass"
                if comp_x["kind"] == "L" and comp_b["kind"] == "C"
                else "highpass"
                if comp_x["kind"] == "C" and comp_b["kind"] == "L"
                else "bandpass"
            )
            arc1, arc2 = _arc_points_series_then_shunt(z_l, x_val, b_val, z0_ohm)
            s11_after = []
            for f_hz, zf in zip(freqs_sweep, z_sweep, strict=False):
                if zf is None:
                    s11_after.append(0.0)
                    continue
                wf = 2.0 * math.pi * f_hz
                z_m = zf + 1j * _elem_reactance_at_w(comp_x, wf)
                if abs(z_m) <= 1e-12:
                    s11_after.append(0.0)
                    continue
                y_in = (1.0 / z_m) + 1j * _elem_susceptance_at_w(comp_b, wf)
                if abs(y_in) <= 1e-12:
                    s11_after.append(0.0)
                    continue
                z_in = 1.0 / y_in
                s11_after.append(
                    round(float(20.0 * math.log10(max(abs(_gamma_from_z(z_in, z0_ohm)), 1e-6))), 3)
                )
            z_m0 = z_l + 1j * _elem_reactance_at_w(comp_x, w0)
            y_in_0 = (1.0 / z_m0) + 1j * _elem_susceptance_at_w(comp_b, w0)
            z_in_0 = 1.0 / y_in_0
            s11_after_f0 = float(20.0 * math.log10(max(abs(_gamma_from_z(z_in_0, z0_ohm)), 1e-6)))
            raw_solutions.append(
                {
                    "id": f"case_b_{idx_root + 1}",
                    "topology": "series_load_shunt_src",
                    "topology_label_zh": "负载端串联 → 源端并联",
                    "topology_label_en": "Series at Load → Shunt at Source",
                    "filter_kind": kind,
                    "loaded_q": _sf(q_val, 3),
                    "shunt_at_load": None,
                    "series_elem": comp_x,
                    "shunt_at_source": comp_b,
                    "arc1": arc1,
                    "arc2": arc2,
                    "s11_before_db_at_f0": _sf(s11_before_f0, 2),
                    "s11_after_db_at_f0": _sf(s11_after_f0, 2),
                    "bw_10db_ghz": _sf(_bandwidth_10db_ghz(freqs_ghz, s11_after, f0_hz / 1e9), 4),
                    "s11_after_db": s11_after,
                }
            )

    return {
        "feasible": True,
        "port": p + 1,
        "z0_ohm": z0_ohm,
        "freq_ghz": _sf(f0_hz / 1e9, 4),
        "z_load_re_ohm": _sf(r_l, 3),
        "z_load_im_ohm": _sf(x_l, 3),
        "gamma_load": {"re": _sf(gamma_l.real, 4), "im": _sf(gamma_l.imag, 4)},
        "s11_before_db_at_f0": _sf(s11_before_f0, 2),
        "sweep_freq_ghz": freqs_ghz,
        "s11_before_db": s11_before_db,
        "solutions": raw_solutions,
    }
