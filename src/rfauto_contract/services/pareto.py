"""Live analytical Pareto & physical-limit curve generators for 27 flagship RF-Bounds rules."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rfauto_contract.bounds.analytical_bounds import (
    EXACT_CUBIC_IIP3_MINUS_IP1DB_DB,
    compute_adc_enob_ceiling,
    compute_balun_cmrr_db,
    compute_bondwire_inductance_h,
    compute_chu_q,
    compute_class_b_backoff_efficiency,
    compute_coax_max_power_w,
    compute_coax_te11_cutoff_hz,
    compute_coax_z0_ohm,
    compute_cohn_il_db,
    compute_coupler_min_thru_loss_db,
    compute_dielectric_loss_db_per_m,
    compute_doherty_efficiency,
    compute_evm_floor_pct,
    compute_field_boundaries_m,
    compute_fspl_db,
    compute_irr_db,
    compute_leeson_phase_noise_dbc_hz,
    compute_max_fbw,
    compute_max_grating_free_spacing_m,
    compute_mds_sensitivity_dbm,
    compute_mimo_jensen_upper_bound_bps,
    compute_multisection_max_fbw,
    compute_pa_drain_efficiency_ceiling,
    compute_pa_junction_temp_c,
    compute_rect_wg_cutoff_hz,
    compute_rect_wg_te10_alpha_db_per_m,
    compute_rozanov_min_thickness_m,
    compute_series_inductor_s11_db,
    compute_skew_mode_conversion,
    compute_via_inductance_h,
)
from rfauto_contract.core.units import (
    parse_bool,
    parse_capacitance_f,
    parse_db,
    parse_dimensionless,
    parse_frequency_hz,
    parse_impedance_ohm,
    parse_length_m,
    parse_time_s,
)

_C0 = 299_792_458.0
_K_B = 1.380649e-23

PARETO_RULE_KEYS: frozenset[str] = frozenset(
    {
        # Original 15
        "chu_harrington",
        "bode_fano_canonical",
        "lossless_reciprocal_3port",
        "power_handling_breakdown",
        "balun_phase_amp_balance",
        "pa_efficiency",
        "rozanov_absorber",
        "aperture_array",
        "thermal_noise_adc_enob",
        "coupled_line_directivity",
        "cohn_filter_loss",
        "mimo_capacity_svd",
        "skin_effect_loss",
        "phase_noise_leeson_jitter",
        "link_budget_shannon",
        # v2.0.0 additions (12 new => 27 total)
        "multisection_transformer",
        "coax_te11_cutoff",
        "waveguide_wall_loss",
        "diff_skew_mode_conversion",
        "bondwire_via_inductance",
        "antenna_far_field_distance",
        "doherty_backoff_efficiency",
        "pa_thermal_junction",
        "image_rejection_irr",
        "thermal_mds_sensitivity",
        "evm_snr_phase_noise",
        "p1db_iip3_cubic_relation",
    }
)


def _rlist(arr: np.ndarray | list[float]) -> list[float]:
    return [round(float(v), 4) if math.isfinite(float(v)) else 0.0 for v in arr]


def compute_pareto_curve(
    rule_key: str, config: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Compute a live analytical Pareto / physical-limit curve for 27 flagship RF-Bounds rules."""
    try:
        return _compute_pareto_curve_impl(rule_key, config)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None


def _make_curve(
    rule_key: str,
    title: str,
    x_label: str,
    y_label: str,
    x_vals: np.ndarray | list[float] | list[int],
    series: list[tuple[str, str, np.ndarray | list[float]]],
    design_point: dict[str, Any] | None,
    annotation: str,
) -> dict[str, Any]:
    """Declarative builder for normalized Pareto curve payloads."""
    return {
        "rule_key": rule_key,
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "x": (
            [int(x) for x in x_vals]
            if isinstance(x_vals, list) and x_vals and isinstance(x_vals[0], int)
            else [round(float(x), 4) for x in x_vals]
        ),
        "series": [{"name": nm, "color": col, "y": _rlist(ys)} for nm, col, ys in series],
        "design_point": design_point,
        "annotation": annotation,
    }


def _compute_pareto_curve_impl(
    rule_key: str, config: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    cfg = dict(config or {})
    key = rule_key.removeprefix("bounds.")

    if key in ("chu_harrington", "chu", "small_antenna"):
        vswr = float(cfg.get("target_vswr", 2.0))
        eta = max(0.05, min(1.0, float(cfg.get("min_radiation_efficiency", 0.9))))
        single_mode = parse_bool(cfg.get("single_mode_linear_pol", False), default=False)
        gamma = max(1e-6, min(0.999, (vswr - 1.0) / (vswr + 1.0)))
        ka_vals = np.linspace(0.2, 1.0, 41)
        # Delegate directly to analytical_bounds (exact series-RLC FBW, eliminates +22% drift).
        q_chus = [compute_chu_q(float(k), dual_mode=not single_mode) for k in ka_vals]
        fbw_unmatched = [
            100.0
            * compute_max_fbw(q, efficiency=eta, max_gamma=gamma, matching_stages="none")
            for q in q_chus
        ]
        fbw_bf = [
            100.0
            * compute_max_fbw(q, efficiency=eta, max_gamma=gamma, matching_stages="multi_stage")
            for q in q_chus
        ]
        dp: dict[str, Any] | None = None
        try:
            f0 = parse_frequency_hz(cfg.get("f0", "2.4 GHz"))
            rad = parse_length_m(cfg.get("enclosing_sphere_radius", "10 mm"))
            ka_pt = 2.0 * math.pi * f0 * rad / _C0
            fbw_pt = float(cfg.get("target_fbw", 0.05)) * 100.0
            if 0.05 <= ka_pt <= 1.2:
                dp = {"x": round(ka_pt, 4), "y": round(fbw_pt, 3), "label": f"ka={ka_pt:.2f}"}
        except Exception:  # noqa: BLE001
            dp = None
        mode_note = "single-mode linear pol" if single_mode else "dual-mode lower bound"
        return _make_curve(
            "chu_harrington",
            "Chu-Harrington: FBW Ceiling vs Electrical Size (ka)",
            "ka (rad)",
            "Max FBW (%)",
            ka_vals,
            [
                ("Unmatched 1-Res (%)", "#4D9DFF", fbw_unmatched),
                ("Bode-Fano Matched (%)", "#3DD68C", fbw_bf),
            ],
            dp,
            f"VSWR={vswr:.2f}, eta={eta:.2f} ({mode_note})",
        )

    if key in ("bode_fano_canonical", "bode_fano"):
        r_ohm = float(cfg.get("r_ohm", 50.0))
        try:
            c_f = parse_capacitance_f(cfg.get("c_f", "1 pF"))
        except Exception:  # noqa: BLE001
            c_f = 1e-12
        rl_vals = np.linspace(3.0, 25.0, 45)
        gamma_arr = np.power(10.0, -rl_vals / 20.0)
        tau = max(1e-15, r_ohm * c_f)
        bw_ghz = 1.0 / (2.0 * tau * np.log(1.0 / gamma_arr)) / 1e9
        dp = None
        try:
            rl_pt = abs(float(cfg.get("target_s11_db", -10.0)))
            f_lo = parse_frequency_hz(cfg.get("f_low", "2 GHz"))
            f_hi = parse_frequency_hz(cfg.get("f_high", "4 GHz"))
            bw_pt = max(0.0, (f_hi - f_lo) / 1e9)
            dp = {"x": round(rl_pt, 2), "y": round(bw_pt, 3), "label": f"{bw_pt:.2f} GHz"}
        except Exception:  # noqa: BLE001
            dp = None
        return _make_curve(
            "bode_fano_canonical",
            f"Bode-Fano Parallel RC ({r_ohm:g} Ohm, {c_f * 1e12:.2g} pF)",
            "Target Return Loss (dB)",
            "Max Bandwidth (GHz)",
            rl_vals,
            [("Max BW (GHz)", "#4D9DFF", bw_ghz)],
            dp,
            "Rectangular passband limit: BW * ln(1/|Gamma|) <= 1/(2RC)",
        )

    if key in ("lossless_reciprocal_3port", "lossless_3port"):
        s11 = np.linspace(0.0, 0.5, 51)
        s_other_min = np.maximum(0.0, (1.0 - s11) / 2.0)
        rl_other_db = -20.0 * np.log10(np.maximum(s_other_min, 1e-6))
        s11_db = -20.0 * np.log10(np.maximum(s11, 1e-3))
        s11_cap = float(np.max(rl_other_db)) + 10.0
        dp = {"x": 0.333, "y": 9.542, "label": "Equal (-9.54 dB)"}
        if cfg.get("s11_max_db") is not None:
            s1_lin = min(0.5, 10.0 ** (-abs(float(cfg["s11_max_db"])) / 20.0))
            dp = {
                "x": round(s1_lin, 3),
                "y": round(abs(float(cfg["s11_max_db"])), 2),
                "label": f"|S11|={s1_lin:.2f}",
            }
        return _make_curve(
            "lossless_reciprocal_3port",
            "Takagi 3-Port Bound: Min Worst-Port RL vs |S11|",
            "|S11| (linear)",
            "Best Worst-Port RL (dB)",
            s11,
            [
                ("Worst-Port RL Limit (dB)", "#FF6B7A", rl_other_db),
                ("Port-1 RL (dB)", "#8C9BB1", np.minimum(s11_cap, s11_db)),
            ],
            dp,
            "Equal 3-port match ceiling = -9.54 dB (|Sii| = 1/3)",
        )

    if key in ("power_handling_breakdown", "power_breakdown"):
        er = max(1.0, float(cfg.get("er", 1.0)))
        sqrt_er = math.sqrt(er)
        b_ref_m = 3.5e-3
        e_ref = 3.0e6
        # Peak coaxial power occurs at b/a = exp(0.5) => Z0_opt = 30 / sqrt(er) Ohm.
        p_opt = compute_coax_max_power_w(b_ref_m * math.exp(-0.5), b_ref_m, e_ref, er=er)
        z_opt = 30.0 / sqrt_er
        z_vals = np.linspace(max(5.0, z_opt * 0.3), max(100.0, 100.0 / sqrt_er), 91)
        p_norm = [
            compute_coax_max_power_w(
                b_ref_m * math.exp(-float(z) * sqrt_er / 60.0), b_ref_m, e_ref, er=er
            )
            / p_opt
            for z in z_vals
        ]
        dp = None
        try:
            a_m = parse_length_m(cfg.get("inner_r", "1.5 mm"))
            b_m = parse_length_m(cfg.get("outer_r", "3.5 mm"))
            if b_m > a_m > 0.0:
                z_pt = compute_coax_z0_ohm(a_m, b_m, er=er)
                p_pt = compute_coax_max_power_w(a_m, b_m, e_ref, er=er) / compute_coax_max_power_w(
                    b_m * math.exp(-0.5), b_m, e_ref, er=er
                )
                dp = {"x": round(z_pt, 2), "y": round(p_pt, 3), "label": f"{z_pt:.1f} Ω"}
        except Exception:  # noqa: BLE001
            dp = None
        return _make_curve(
            "power_handling_breakdown",
            f"Coax Breakdown Power vs Impedance (Fixed Outer Radius b, εr={er:g})",
            "Coax Z0 (Ohm)",
            "Normalized P_max",
            z_vals,
            [("Normalized P_max", "#3DD68C", p_norm)],
            dp,
            f"SymPy optimum: b/a = exp(0.5) => Z0 = {z_opt:.1f} Ω (εr={er:g})",
        )

    if key in ("balun_phase_amp_balance", "balun_cmrr"):
        amp_db = float(cfg.get("amp_imbalance_db", 0.5))
        phi_deg = np.linspace(0.0, 20.0, 41)
        cmrr = np.array(
            [min(120.0, compute_balun_cmrr_db(amp_db, float(p))) for p in phi_deg],
            dtype=np.float64,
        )
        dp = {
            "x": round(float(cfg.get("phase_imbalance_deg", 5.0)), 2),
            "y": round(float(cfg.get("target_cmrr_db", 20.0)), 2),
            "label": f"{float(cfg.get('target_cmrr_db', 20.0)):.0f} dB",
        }
        return _make_curve(
            "balun_phase_amp_balance",
            f"Balun CMRR Ceiling vs Phase Error (Amp = {amp_db:g} dB)",
            "Phase Imbalance (deg)",
            "CMRR Ceiling (dB)",
            phi_deg,
            [("CMRR Ceiling (dB)", "#A99CFA", cmrr)],
            dp,
            "Exact balance identity: |(1 + alpha*exp(j*phi))/(1 - alpha*exp(j*phi))|",
        )

    if key == "pa_efficiency":
        thetas = np.linspace(15.0, 180.0, 56)
        eff_pct = np.array(
            [
                compute_pa_drain_efficiency_ceiling(
                    "conduction", conduction_angle_rad=math.radians(float(th))
                )
                * 100.0
                for th in thetas
            ]
        )
        mode_deg = {"class_a": 180.0, "class_ab": 120.0, "class_b": 90.0, "class_c": 60.0}
        m_key = str(cfg.get("pa_mode", "class_b")).lower()
        x_pt = mode_deg.get(m_key, 90.0)
        y_pt = float(cfg.get("target_drain_efficiency", 0.70)) * 100.0
        return _make_curve(
            "pa_efficiency",
            "Ideal PA Drain Efficiency vs Half Conduction Angle",
            "Half Conduction Angle θ (deg)",
            "Drain Efficiency (%)",
            thetas,
            [("Ideal η_D (%)", "#F0A868", eff_pct)],
            {"x": x_pt, "y": round(y_pt, 1), "label": f"{m_key} ({y_pt:.0f}%)"},
            "Class A = 50% (180°) · Class B = 78.54% (90°) · Class F_3rd = 75%",
        )

    if key == "rozanov_absorber":
        r_db_vals = np.linspace(5.0, 30.0, 51)
        try:
            f_lo = parse_frequency_hz(cfg.get("f_low", "4 GHz"))
            f_hi = parse_frequency_hz(cfg.get("f_high", "12 GHz"))
            mu_s = max(0.1, float(cfg.get("mu_static", 1.0)))
            d_pt = parse_length_m(cfg.get("thickness", "5 mm")) * 1e3
        except Exception:  # noqa: BLE001
            f_lo, f_hi, mu_s, d_pt = 4e9, 12e9, 1.0, 5.0
        d_mins = np.array(
            [
                compute_rozanov_min_thickness_m(f_lo, f_hi, -float(r), mu_static=mu_s) * 1e3
                for r in r_db_vals
            ]
        )
        r_pt = abs(float(cfg.get("target_reflection_db", -10.0)))
        return _make_curve(
            "rozanov_absorber",
            "Rozanov Causal Absorber Thickness Floor",
            "Target Return Loss |R| (dB)",
            "Min Thickness (mm)",
            r_db_vals,
            [("d_min (mm)", "#F0A868", d_mins)],
            {"x": round(r_pt, 1), "y": round(d_pt, 2), "label": f"{d_pt:.1f} mm"},
            f"f={f_lo / 1e9:.1f}–{f_hi / 1e9:.1f} GHz, μs={mu_s:g} (metal-backed)",
        )

    if key == "aperture_array":
        scans = np.linspace(0.0, 75.0, 51)
        f_max = parse_frequency_hz(cfg.get("f_max", "30 GHz"))
        lam_min = _C0 / max(f_max, 1e6)
        d_rect = np.array(
            [
                compute_max_grating_free_spacing_m(f_max, float(s), lattice="rectangular") / lam_min
                for s in scans
            ]
        )
        d_tri = np.array(
            [
                compute_max_grating_free_spacing_m(f_max, float(s), lattice="triangular") / lam_min
                for s in scans
            ]
        )
        dp = None
        try:
            sp_m = parse_length_m(cfg.get("element_spacing", "5 mm"))
            sc_pt = float(cfg.get("max_scan_deg", 45.0))
            dp = {
                "x": round(sc_pt, 1),
                "y": round(sp_m / lam_min, 3),
                "label": f"{sp_m / lam_min:.2f} λ",
            }
        except Exception:  # noqa: BLE001
            dp = None
        return _make_curve(
            "aperture_array",
            "Grating-Lobe-Free Spacing Limit at f_max",
            "Max Scan Angle |θ| (deg)",
            "d / λ_min",
            scans,
            [
                ("Rectangular Lattice", "#4D9DFF", d_rect),
                ("Triangular Lattice", "#3DD68C", d_tri),
            ],
            dp,
            f"f_max={f_max / 1e9:.1f} GHz (λ_min={lam_min * 1e3:.2f} mm)",
        )

    if key == "thermal_noise_adc_enob":
        f_vals_ghz = np.linspace(0.1, 5.0, 50)
        n_bits = float(cfg.get("n_bits", 12))
        try:
            j_s = parse_time_s(cfg.get("jitter", "100 fs"))
            f_pt = parse_frequency_hz(cfg.get("f_in", "1 GHz")) / 1e9
        except Exception:  # noqa: BLE001
            j_s, f_pt = 100e-15, 1.0
        enob_nom = np.array(
            [compute_adc_enob_ceiling(n_bits, float(f) * 1e9, j_s)[2] for f in f_vals_ghz]
        )
        enob_half = np.array(
            [compute_adc_enob_ceiling(n_bits, float(f) * 1e9, j_s * 0.5)[2] for f in f_vals_ghz]
        )
        enob_dbl = np.array(
            [compute_adc_enob_ceiling(n_bits, float(f) * 1e9, j_s * 2.0)[2] for f in f_vals_ghz]
        )
        t_enob = float(cfg.get("target_enob", 9.0))
        return _make_curve(
            "thermal_noise_adc_enob",
            f"ADC ENOB Ceiling vs Input Frequency ({n_bits:g}-bit)",
            "Input Frequency f_in (GHz)",
            "ENOB (bits)",
            f_vals_ghz,
            [
                (f"Jitter={j_s * 1e15:.0f} fs", "#F0A868", enob_nom),
                ("0.5× Jitter", "#3DD68C", enob_half),
                ("2× Jitter", "#FF6B7A", enob_dbl),
            ],
            {"x": round(f_pt, 2), "y": round(t_enob, 2), "label": f"{t_enob} b"},
            "Walden / IEEE Std 1241 quantization + aperture jitter ceiling",
        )

    if key == "coupled_line_directivity":
        c_vals = np.linspace(3.0, 25.0, 45)
        il_vals = np.array([compute_coupler_min_thru_loss_db(float(c)) for c in c_vals])
        c_pt = abs(float(cfg.get("coupling_db", 10.0)))
        il_pt = abs(float(cfg.get("max_thru_loss_db", 0.8)))
        return _make_curve(
            "coupled_line_directivity",
            "Passive Coupler Minimum Thru Insertion Loss",
            "Coupling Factor |C| (dB)",
            "Min Thru Loss (dB)",
            c_vals,
            [("Min Thru IL (dB)", "#4D9DFF", il_vals)],
            {"x": round(c_pt, 1), "y": round(il_pt, 2), "label": f"{il_pt:.2f} dB"},
            "Energy conservation: IL_min = -10 log10(1 - 10^(-C/10))",
        )

    if key == "cohn_filter_loss":
        qu_vals = np.linspace(50.0, 1200.0, 47)
        order = int(cfg.get("order", 5))
        proto = str(cfg.get("prototype", "chebyshev"))
        rip = float(cfg.get("ripple_db", 0.1))
        try:
            f_lo = parse_frequency_hz(cfg.get("f_low", "3.4 GHz"))
            f_hi = parse_frequency_hz(cfg.get("f_high", "3.6 GHz"))
            fbw = max(1e-4, (f_hi - f_lo) / (0.5 * (f_hi + f_lo)))
        except Exception:  # noqa: BLE001
            fbw = 0.057
        ils = np.array(
            [
                compute_cohn_il_db(order, fbw=fbw, qu=float(q), prototype=proto, ripple_db=rip)
                for q in qu_vals
            ]
        )
        qu_pt = float(cfg.get("estimated_qu", 150.0))
        il_pt = compute_cohn_il_db(order, fbw=fbw, qu=qu_pt, prototype=proto, ripple_db=rip)
        return _make_curve(
            "cohn_filter_loss",
            f"Cohn Midband Filter Loss vs Qu (N={order}, FBW={fbw * 100:.1f}%)",
            "Unloaded Resonator Qu",
            "Midband IL0 (dB)",
            qu_vals,
            [("Cohn IL0 (dB)", "#F0A868", ils)],
            {"x": round(qu_pt, 0), "y": round(il_pt, 2), "label": f"{il_pt:.2f} dB"},
            f"Tier 3 model benchmark ({proto}, ripple={rip} dB)",
        )

    if key == "mimo_capacity_svd":
        snr_vals = np.linspace(0.0, 30.0, 31)
        bw_hz = parse_frequency_hz(cfg.get("bandwidth", "20 MHz"))
        n_tx = int(cfg.get("n_tx", 4))
        n_rx = int(cfg.get("n_rx", 4))
        c_mimo = np.array(
            [
                compute_mimo_jensen_upper_bound_bps(bw_hz, float(s), n_tx, n_rx) / 1e6
                for s in snr_vals
            ]
        )
        c_siso = np.array(
            [compute_mimo_jensen_upper_bound_bps(bw_hz, float(s), 1, 1) / 1e6 for s in snr_vals]
        )
        snr_pt = float(cfg.get("snr_db", 20.0))
        rate_pt = float(cfg.get("target_rate_bps", 1e8)) / 1e6
        return _make_curve(
            "mimo_capacity_svd",
            f"MIMO Capacity Ceiling ({n_tx}×{n_rx}, {bw_hz / 1e6:.0f} MHz)",
            "SNR (dB)",
            "Capacity (Mbps)",
            snr_vals,
            [
                (f"{n_tx}×{n_rx} MIMO", "#3DD68C", c_mimo),
                ("1×1 SISO", "#8C9BB1", c_siso),
            ],
            {"x": snr_pt, "y": round(rate_pt, 1), "label": f"{rate_pt:.0f} Mbps"},
            "Foschini-Telatar / Jensen upper bound",
        )

    if key == "skin_effect_loss":
        f_ghz_vals = np.linspace(1.0, 40.0, 40)
        try:
            length_m = parse_length_m(cfg.get("length", "50 mm"))
            f_pt = parse_frequency_hz(cfg.get("freq", "10 GHz")) / 1e9
        except Exception:  # noqa: BLE001
            length_m, f_pt = 0.05, 10.0
        er_eff = float(cfg.get("er_eff", 3.5))
        tan_d = float(cfg.get("tan_delta", 0.004))
        losses = np.array(
            [
                compute_dielectric_loss_db_per_m(float(f) * 1e9, er_eff, tan_d) * length_m
                for f in f_ghz_vals
            ]
        )
        max_l = float(cfg.get("max_loss_db", 3.0))
        return _make_curve(
            "skin_effect_loss",
            f"Dielectric Min Attenuation ({length_m * 1e3:.0f} mm, εr={er_eff:g})",
            "Frequency (GHz)",
            "Min Dielectric Loss (dB)",
            f_ghz_vals,
            [("Dielectric Floor (dB)", "#F0A868", losses)],
            {"x": round(f_pt, 1), "y": round(max_l, 2), "label": f"{max_l} dB"},
            f"tanδ={tan_d:g} (conductor skin loss adds on top)",
        )

    if key == "phase_noise_leeson_jitter":
        offsets_khz = np.geomspace(10.0, 10000.0, 45)
        f0 = parse_frequency_hz(cfg.get("f0", "10 GHz"))
        q_l = float(cfg.get("q_loaded", 200.0))
        nf_db = float(cfg.get("nf_db", 3.0))
        p_sig = float(cfg.get("p_sig_dbm", 10.0))
        pn = np.array(
            [
                compute_leeson_phase_noise_dbc_hz(f0, float(off) * 1e3, q_l, p_sig, nf_db=nf_db)
                for off in offsets_khz
            ]
        )
        log_x = [round(math.log10(float(o)), 3) for o in offsets_khz]
        try:
            off_pt_khz = parse_frequency_hz(cfg.get("offset_freq", "1 MHz")) / 1e3
            x_pt = math.log10(max(10.0, off_pt_khz))
        except Exception:  # noqa: BLE001
            x_pt = 3.0
        pn_pt = float(cfg.get("target_pn_dbc_hz", -120.0))
        return _make_curve(
            "phase_noise_leeson_jitter",
            f"Leeson SSB Phase Noise Floor (f0={f0 / 1e9:.1f} GHz, QL={q_l:g})",
            "log10(Offset kHz) [1=10kHz, 3=1MHz, 4=10MHz]",
            "L(f) (dBc/Hz)",
            log_x,
            [("Thermal Floor (dBc/Hz)", "#4D9DFF", pn)],
            {"x": round(x_pt, 2), "y": round(pn_pt, 1), "label": f"{pn_pt} dBc/Hz"},
            f"P_sig={p_sig:g} dBm, NF={nf_db:g} dB (Leeson 1966)",
        )

    if key == "link_budget_shannon":
        dists_km = np.linspace(0.2, 15.0, 50)
        freq_hz = parse_frequency_hz(cfg.get("freq", "2.4 GHz"))
        bw_hz = parse_frequency_hz(cfg.get("bandwidth", "20 MHz"))
        tx = float(cfg.get("tx_power_dbm", 20.0))
        gt = float(cfg.get("tx_gain_dbi", 2.0))
        gr = float(cfg.get("rx_gain_dbi", 2.0))
        nf = float(cfg.get("nf_db", cfg.get("rx_nf_db", 5.0)))
        noise_dbm = 10.0 * math.log10(_K_B * 290.0 * bw_hz * 1e3) + nf
        snrs = np.array(
            [tx + gt + gr - compute_fspl_db(freq_hz, float(d) * 1e3) - noise_dbm for d in dists_km]
        )
        d_pt = parse_length_m(cfg.get("distance", "1 km")) / 1e3
        s_pt = float(cfg.get("target_snr_db", 15.0))
        return _make_curve(
            "link_budget_shannon",
            f"Free-Space Link SNR vs Distance ({freq_hz / 1e9:.1f} GHz)",
            "Distance (km)",
            "Achievable SNR (dB)",
            dists_km,
            [("SNR (dB)", "#3DD68C", snrs)],
            {"x": round(d_pt, 2), "y": round(s_pt, 1), "label": f"{s_pt} dB"},
            f"Tx={tx:g} dBm, BW={bw_hz / 1e6:.0f} MHz, NF={nf:g} dB",
        )

    # --- v2.0.0 Pareto curves (B29-B40) ---

    if key in ("multisection_transformer", "quarter_wave", "chebyshev_transformer"):
        z0 = parse_impedance_ohm(cfg.get("z0_ohm", 50.0))
        zl = parse_impedance_ohm(cfg.get("zl_ohm", 100.0))
        rl_db = abs(parse_db(cfg.get("target_s11_db", -20.0)))
        gamma_m = 10.0 ** (-rl_db / 20.0)
        n_vals = np.arange(1, 9)
        fbw_cheb = [
            compute_multisection_max_fbw(z0, zl, int(n), gamma_m, prototype="chebyshev") * 100.0
            for n in n_vals
        ]
        fbw_bin = [
            compute_multisection_max_fbw(z0, zl, int(n), gamma_m, prototype="binomial") * 100.0
            for n in n_vals
        ]
        n_pt = int(parse_dimensionless(cfg.get("n_sections", 3)))
        f_pt = float(cfg.get("target_fbw", 0.65)) * 100.0
        return _make_curve(
            "multisection_transformer",
            f"Multisection Transformer Max FBW ({z0:g}->{zl:g} Ω, RL={rl_db:g} dB)",
            "Sections N",
            "Max FBW (%)",
            [int(n) for n in n_vals],
            [
                ("Chebyshev (%)", "#3DD68C", fbw_cheb),
                ("Binomial (%)", "#4D9DFF", fbw_bin),
            ],
            {"x": n_pt, "y": round(f_pt, 1), "label": f"N={n_pt} ({f_pt:.0f}%)"},
            "Pozar §5.5–§5.6 exact Binomial & Chebyshev bandwidth ceilings",
        )

    if key in ("coax_te11_cutoff", "coax_cutoff"):
        a_m = parse_length_m(cfg.get("inner_r", "0.635 mm"))
        b_m = parse_length_m(cfg.get("outer_r", "1.46 mm"))
        er = max(1.0, float(cfg.get("er", 1.0)))
        ratios = np.linspace(1.3, 4.5, 41)
        fcs = [compute_coax_te11_cutoff_hz(b_m / float(r), b_m, er=er) / 1e9 for r in ratios]
        z0_pt = compute_coax_z0_ohm(a_m, b_m, er=er)
        f_pt = parse_frequency_hz(cfg.get("freq_max", "40 GHz")) / 1e9
        r_pt = b_m / max(a_m, 1e-9)
        return _make_curve(
            "coax_te11_cutoff",
            f"Coax Exact TE11 Cutoff vs Radius Ratio b/a (b={b_m * 1e3:.2f} mm)",
            "Ratio b / a",
            "TE11 Cutoff (GHz)",
            ratios,
            [("f_c,TE11 (GHz)", "#F0A868", fcs)],
            {"x": round(r_pt, 2), "y": round(f_pt, 1), "label": f"Z0={z0_pt:.1f} Ω"},
            f"Exact Bessel root J1'Y1' - J1'Y1' = 0 (εr={er:g})",
        )

    if key in ("waveguide_wall_loss", "wg_loss"):
        a_m = parse_length_m(cfg.get("a", "22.86 mm"))
        b_m = parse_length_m(cfg.get("b", "10.16 mm"))
        sigma = float(cfg.get("sigma_s_per_m", 5.8e7))
        er = float(cfg.get("er", 1.0))
        fc = compute_rect_wg_cutoff_hz(a_m, b_m, 1, 0, er=er)
        freqs_hz = np.linspace(1.08 * fc, 3.0 * fc, 48)
        alphas = [
            compute_rect_wg_te10_alpha_db_per_m(a_m, b_m, float(f), sigma_s_per_m=sigma, er=er)
            for f in freqs_hz
        ]
        f_pt = parse_frequency_hz(cfg.get("freq", "10 GHz")) / 1e9
        len_m = parse_length_m(cfg.get("length", "100 mm"))
        a_pt = abs(parse_db(cfg.get("max_loss_db", 0.1))) / max(len_m, 1e-6)
        return _make_curve(
            "waveguide_wall_loss",
            f"TE10 Wall Attenuation (fc={fc / 1e9:.2f} GHz, min ≈2.4×fc)",
            "Frequency (GHz)",
            "α_c (dB/m)",
            freqs_hz / 1e9,
            [("α_c (dB/m)", "#4D9DFF", alphas)],
            {"x": round(f_pt, 2), "y": round(a_pt, 3), "label": f"{a_pt:.2f} dB/m"},
            "Pozar §3.3 Eq. (3.96) — diverges as f → fc+",
        )

    if key in ("diff_skew_mode_conversion", "diff_skew"):
        freq_hz = parse_frequency_hz(cfg.get("freq", "28 GHz"))
        f_vals = np.linspace(1.0, max(40.0, freq_hz / 1e9 * 1.4), 50)
        skew_s = abs(parse_time_s(cfg.get("skew", "2 ps")))
        s21_lin = 10.0 ** (float(cfg.get("s21_db", 0.0)) / 20.0)
        scds = [
            20.0
            * math.log10(
                max(compute_skew_mode_conversion(float(f) * 1e9, skew_s, s21_lin=s21_lin)[1], 1e-5)
            )
            for f in f_vals
        ]
        lim_pt = parse_db(cfg.get("max_scd21_db", -12.0))
        return _make_curve(
            "diff_skew_mode_conversion",
            f"Intra-Pair Skew Mode Conversion |SCD21| (Δt={skew_s * 1e12:g} ps)",
            "Frequency (GHz)",
            "|SCD21| (dB)",
            f_vals,
            [("|SCD21| (dB)", "#FF6B7A", scds)],
            {"x": round(freq_hz / 1e9, 1), "y": round(lim_pt, 1), "label": f"{lim_pt:.0f} dB"},
            "Exact conservation: |SDD21|^2 + |SCD21|^2 = |S21|^2",
        )

    if key in ("bondwire_via_inductance", "bondwire", "via_inductance"):
        struct = str(cfg.get("structure", "bondwire")).lower()
        d_m = parse_length_m(cfg.get("diameter", "25 um"))
        freq_hz = parse_frequency_hz(cfg.get("freq", "10 GHz"))
        z0 = parse_impedance_ohm(cfg.get("z0_ohm", 50.0))
        lens_um = np.linspace(max(120.0, d_m * 1e6 * 4.5), 2000.0, 40)
        s11s = []
        for lum in lens_um:
            lm = float(lum) * 1e-6
            lh = (
                compute_bondwire_inductance_h(lm, d_m)
                if struct == "bondwire"
                else compute_via_inductance_h(lm, d_m)
            )
            s11s.append(compute_series_inductor_s11_db(lh, freq_hz, z0_ohm=z0))
        len_key = "length" if cfg.get("length") is not None else "height"
        l_pt = parse_length_m(cfg.get(len_key, "500 um")) * 1e6
        lim_pt = -abs(parse_db(cfg.get("max_s11_db", -10.0)))
        return _make_curve(
            "bondwire_via_inductance",
            (
                f"{struct.title()} Reflection |S11| vs Length "
                f"(d={d_m * 1e6:g} µm, {freq_hz / 1e9:g} GHz)"
            ),
            "Length / Height (µm)",
            "|S11| (dB)",
            lens_um,
            [("|S11| (dB)", "#F0A868", s11s)],
            {"x": round(l_pt, 0), "y": round(lim_pt, 1), "label": f"{l_pt:.0f} µm"},
            "Rosa/Grover wire & Goldfarb-Pucel via exact reactance",
        )

    if key in ("antenna_far_field_distance", "far_field", "fraunhofer"):
        freq_hz = parse_frequency_hz(cfg.get("freq", "28 GHz"))
        d_vals = np.linspace(0.02, 0.30, 40)
        r_ff = [compute_field_boundaries_m(freq_hz, float(d))[1] for d in d_vals]
        r_re = [compute_field_boundaries_m(freq_hz, float(d))[0] for d in d_vals]
        d_pt = parse_length_m(cfg.get("aperture_d", "100 mm"))
        r_pt = parse_length_m(cfg.get("chamber_distance", "2.5 m"))
        return _make_curve(
            "antenna_far_field_distance",
            f"Fraunhofer Far-Field Distance (f={freq_hz / 1e9:g} GHz)",
            "Antenna Aperture D (m)",
            "Minimum Distance (m)",
            d_vals,
            [
                ("Fraunhofer 2D²/λ", "#3DD68C", r_ff),
                ("Reactive 0.62√(D³/λ)", "#4D9DFF", r_re),
            ],
            {"x": round(d_pt, 3), "y": round(r_pt, 2), "label": f"{r_pt:.2f} m"},
            "Balanis §2.2.4 — exact spherical taper ≤22.5° at R_FF",
        )

    if key in ("doherty_backoff_efficiency", "doherty_eff"):
        obos = np.linspace(0.0, 12.0, 49)
        peak_obo = float(cfg.get("doherty_peak_obo_db", 6.0206))
        eta_doh = [compute_doherty_efficiency(float(o), peak_obo_db=peak_obo) * 100.0 for o in obos]
        eta_b = [compute_class_b_backoff_efficiency(float(o)) * 100.0 for o in obos]
        o_pt = float(cfg.get("obo_db", 6.0))
        raw_t = float(cfg.get("target_drain_efficiency", 0.65))
        t_pt = raw_t if raw_t > 1.0 else raw_t * 100.0
        return _make_curve(
            "doherty_backoff_efficiency",
            f"Ideal Doherty vs Class-B Drain Efficiency (Peak OBO={peak_obo:.1f} dB)",
            "Output Back-Off OBO (dB)",
            "Drain Efficiency (%)",
            obos,
            [
                ("Doherty η_D (%)", "#3DD68C", eta_doh),
                ("Class-B η_D (%)", "#8C9BB1", eta_b),
            ],
            {"x": round(o_pt, 2), "y": round(t_pt, 1), "label": f"{t_pt:.0f}%"},
            "Raab (1987): symmetric dip = 2π/9 (69.81%) between peaks",
        )

    if key in ("pa_thermal_junction", "pa_thermal"):
        paes = np.linspace(0.20, 0.85, 40)
        p_out = float(cfg.get("p_out_w", 10.0))
        r_th = float(cfg.get("r_th_c_per_w", 4.5))
        t_amb = float(cfg.get("t_ambient_c", 50.0))
        gain_db = float(cfg.get("gain_db", 15.0))
        duty = float(cfg.get("duty_cycle", 1.0))
        tjs = [
            compute_pa_junction_temp_c(
                p_out, float(p), r_th, t_amb, large_signal_gain_db=gain_db, duty_cycle=duty
            )[1]
            for p in paes
        ]
        pae_pt = float(cfg.get("pae", 0.50)) * 100.0
        tmax_pt = float(cfg.get("t_j_max_c", 150.0))
        return _make_curve(
            "pa_thermal_junction",
            f"PA Junction Temperature vs PAE (Pout={p_out:g} W, Rth={r_th:g} °C/W)",
            "PAE (%)",
            "Junction Temp Tj (°C)",
            paes * 100.0,
            [("Tj (°C)", "#FF6B7A", tjs)],
            {"x": round(pae_pt, 1), "y": round(tmax_pt, 1), "label": f"Limit {tmax_pt:g}°C"},
            f"Ta={t_amb:g}°C, Duty={duty * 100:.0f}% (exact energy conservation)",
        )

    if key in ("image_rejection_irr", "irr", "iq_image"):
        amp_db = float(cfg.get("amp_imbalance_db", 0.3))
        phis = np.linspace(0.2, 15.0, 45)
        irrs = [compute_irr_db(amp_db, float(p)) for p in phis]
        p_pt = float(cfg.get("phase_imbalance_deg", 2.0))
        t_pt = float(cfg.get("target_irr_db", 30.0))
        return _make_curve(
            "image_rejection_irr",
            f"I/Q Image Rejection Ratio vs Phase Error (ΔA={amp_db:g} dB)",
            "LO Phase Error (deg)",
            "IRR Ceiling (dB)",
            phis,
            [("IRR Ceiling (dB)", "#A99CFA", irrs)],
            {"x": round(p_pt, 1), "y": round(t_pt, 1), "label": f"{t_pt:.0f} dB"},
            "Razavi §4.2.3 Eq. (4.35) exact quadrature identity",
        )

    if key in ("thermal_mds_sensitivity", "mds"):
        bws_mhz = np.geomspace(0.1, 1000.0, 45)
        nf_db = float(cfg.get("nf_db", 5.0))
        snr_min = float(cfg.get("snr_min_db", 10.0))
        temp_k = float(cfg.get("temp_k", 290.0))
        mds = [
            compute_mds_sensitivity_dbm(float(b) * 1e6, nf_db, snr_min, temp_k=temp_k)
            for b in bws_mhz
        ]
        log_x = [round(math.log10(float(b)), 3) for b in bws_mhz]
        bw_pt = parse_frequency_hz(cfg.get("bandwidth", "20 MHz")) / 1e6
        t_pt = float(cfg.get("target_sensitivity_dbm", -82.0))
        return _make_curve(
            "thermal_mds_sensitivity",
            f"Receiver Thermal MDS Floor (NF={nf_db:g} dB, SNRmin={snr_min:g} dB)",
            "log10(BW MHz) [0=1MHz, 1=10MHz, 2=100MHz]",
            "MDS Floor (dBm)",
            log_x,
            [("MDS (dBm)", "#3DD68C", mds)],
            {
                "x": round(math.log10(max(0.1, bw_pt)), 2),
                "y": round(t_pt, 1),
                "label": f"{t_pt:.0f} dBm",
            },
            f"kTB = -173.98 dBm/Hz at 290 K (T={temp_k:g} K)",
        )

    if key in ("evm_snr_phase_noise", "evm_floor"):
        snrs = np.linspace(5.0, 45.0, 41)
        pn_deg = float(cfg.get("rms_phase_noise_deg", 1.0))
        evm_pn = [compute_evm_floor_pct(float(s), rms_phase_noise_deg=pn_deg) for s in snrs]
        evm_awgn = [compute_evm_floor_pct(float(s), rms_phase_noise_deg=0.0) for s in snrs]
        s_pt = float(cfg.get("snr_db", 28.0))
        t_pt = float(cfg.get("target_evm_pct", 5.6))
        return _make_curve(
            "evm_snr_phase_noise",
            f"RMS EVM Floor vs SNR (LO σφ={pn_deg:g} deg)",
            "Link SNR (dB)",
            "Min RMS EVM (%)",
            snrs,
            [
                (f"AWGN + {pn_deg:g}° PN", "#FF6B7A", evm_pn),
                ("Pure AWGN", "#4D9DFF", evm_awgn),
            ],
            {"x": round(s_pt, 1), "y": round(t_pt, 2), "label": f"{t_pt:.1f}%"},
            "EVM_min = sqrt(1/SNR + 2(1 - exp(-σφ^2/2)))",
        )

    if key in ("p1db_iip3_cubic_relation", "p1db_iip3"):
        p1dbs = np.linspace(-20.0, 30.0, 51)
        iip3s = [float(p) + EXACT_CUBIC_IIP3_MINUS_IP1DB_DB for p in p1dbs]
        p_pt = float(cfg.get("ip1db_dbm", 0.0))
        i_pt = float(cfg.get("iip3_dbm", 9.6))
        return _make_curve(
            "p1db_iip3_cubic_relation",
            "Memoryless Cubic Nonlinearity: IIP3 = IP1dB + 9.636 dB",
            "IP1dB (dBm)",
            "Ideal IIP3 (dBm)",
            p1dbs,
            [("Ideal Cubic IIP3", "#F0A868", iip3s)],
            {"x": round(p_pt, 1), "y": round(i_pt, 1), "label": f"Δ={i_pt - p_pt:.1f} dB"},
            "Tier 3 benchmark: 10 log10(1 / (1 - 10^(-1/20))) = 9.6357 dB",
        )

    return None
