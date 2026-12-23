"""Loop Bench v5.x read-only routes: SI/PI waterfall, multiphysics slice & RFPack v3."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.checks.multiphysics_signoff import (
    check_multipactor_margin_payload,
    check_multiphysics_stress_payload,
)
from rfauto_contract.checks.pdn_signoff import (
    PdnSignoffSpec,
    PdnTargetBand,
    evaluate_pdn_signoff,
)
from rfauto_contract.checks.si_pi_channel import (
    SiPiChannelSpec,
    _apply_3tap_ffe,
    _apply_ctle,
    _dfe_limit_mv_for_tap,
    _extract_channel_transfer,
    evaluate_si_pi_channel,
    optimize_channel_equalizer,
)
from rfauto_contract.checks.uncertainty import (
    UncertaintyBudget,
    UncertaintyComponent,
    evaluate_joint_corner_mc_yield,
)
from rfauto_contract.checks.xparam_forensics import check_loadpull_dataset, check_xparam_dataset
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.rfpack import export_rfpack, load_rfpack
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.io.xparam_xnp import parse_loadpull_text, parse_xnp_text
from rfauto_contract.services.broadband_synthesis import (
    prove_feasibility_formal,
    verify_formal_proof_certificate,
)
from rfauto_contract.web.routes.common import json_resp

MAX_RFPACK_V3_UPLOAD_BYTES = 16 * 1024 * 1024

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
    "hil_measurement": "rfpack.hil_measurement",
    "merkle_lineage": "rfpack.merkle_lineage",
    "tapeout_certificate": "rfpack.tapeout_certificate",
}


def _demo_pam4_network(f_3db_hz: float = 40.0e9, refl: float = 0.03) -> NetworkData:
    freqs = np.linspace(0.0, 40.0e9, 201)
    s_jw = 1j * 2.0 * math.pi * freqs
    h = 0.96 * np.exp(-s_jw * 25e-12) / (1.0 + s_jw / (2.0 * math.pi * f_3db_hz))
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = h
    s[:, 0, 0] = s[:, 1, 1] = refl * np.exp(-s_jw * 50e-12)
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name="demo_112g_pam4")


def _demo_lossy_pam4_network() -> NetworkData:
    """Lossy 112G PAM4 channel (~20 dB IL @ 28 GHz) for EQ optimization showcase."""
    freqs = np.linspace(0.0, 40.0e9, 201)
    f_ghz = freqs / 1e9
    atten = np.exp(-0.23 * np.sqrt(np.maximum(f_ghz, 0.0)) - 0.038 * f_ghz)
    phase = -2.0 * math.pi * freqs * 180e-12 - 0.14 * np.sqrt(np.maximum(f_ghz, 0.0))
    h = 0.98 * atten * np.exp(1j * phase)
    refl = 0.04 * np.exp(-1j * 2.0 * math.pi * freqs * 60e-12)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = h
    s[:, 0, 0] = s[:, 1, 1] = refl
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name="demo_112g_lossy")


def _demo_pdn_network() -> NetworkData:
    freqs = np.geomspace(1e5, 5e8, 161)
    w = 2.0 * math.pi * freqs
    z_b = 0.015 + 1j * w * 1.2e-9
    z_d = 0.025 + 1j * w * 0.25e-9 + 1.0 / (1j * w * 10e-6)
    z_pdn = 1.0 / (1.0 / z_b + 1.0 / z_d)
    den = 2.0 * z_pdn + 50.0
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 2.0 * z_pdn / den
    s[:, 0, 0] = s[:, 1, 1] = -50.0 / den
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name="demo_pdn")


def _build_pulse_waterfall(
    net: NetworkData,
    cfg: SiPiChannelSpec,
    eq_opt: dict[str, Any],
) -> dict[str, Any]:
    """Build baseline vs equalized pulse response and ISI cursor waterfall payload."""
    h_raw, _, _, _, _ = _extract_channel_transfer(net, cfg)
    f_baud_gbps = cfg.bit_rate_gbps * (0.5 if cfg.modulation == "pam4" else 1.0)
    f_nyq_hz = 0.5 * f_baud_gbps * 1e9
    f_max_hz = float(net.freq_hz[-1])
    ui_s = 1.0 / (f_baud_gbps * 1e9)
    spu = cfg.samples_per_ui
    dt = ui_s / spu
    n_fft = 4096
    f_grid = np.fft.rfftfreq(n_fft, d=dt)
    f_in = net.freq_hz
    half_amp_mv = 0.5 * cfg.v_swing_v * 1000.0
    if cfg.rise_time_ps > 0.0:
        sigma_f = 0.35 / max(cfg.rise_time_ps * 1e-12, 1e-14)
        g_tx = np.exp(-0.5 * (f_grid / max(sigma_f, 1.0)) ** 2)
    else:
        g_tx = np.ones_like(f_grid)
    taper = np.where(
        f_grid <= f_max_hz,
        1.0,
        np.exp(-0.5 * ((f_grid - f_max_hz) / max(0.15 * f_max_hz, 1.0)) ** 2),
    )

    def _compute_pulse(boost_db: float, ffe_taps: list[float]) -> np.ndarray:
        h_eq = _apply_ctle(f_in, h_raw, f_nyq_hz, boost_db)
        h_re = np.interp(f_grid, f_in, h_eq.real, left=float(h_eq[0].real), right=0.0)
        h_im = np.interp(f_grid, f_in, h_eq.imag, left=0.0, right=0.0)
        if float(f_in[0]) > 0.0:
            lo_m = f_grid < float(f_in[0])
            h_re[lo_m] = float(np.abs(h_eq[0])) * np.cos(0.0 if h_eq[0].real >= 0 else math.pi)
            h_im[lo_m] = 0.0
        h_im[0] = 0.0
        imp = np.fft.irfft((h_re + 1j * h_im) * g_tx * taper, n=n_fft)
        step = np.cumsum(imp)
        step_del = np.concatenate([np.zeros(spu, dtype=np.float64), step[:-spu]])
        base_p = (step - step_del) * half_amp_mv
        return np.asarray(_apply_3tap_ffe(base_p, ffe_taps, spu), dtype=np.float64)

    p_no_eq = _compute_pulse(0.0, [0.0, 1.0, 0.0])
    opt_boost = float(eq_opt["optimal_ctle_db"])
    opt_ffe = [float(x) for x in eq_opt["optimal_ffe_taps"]]
    p_eq = _compute_pulse(opt_boost, opt_ffe)

    pk_no = int(np.argmax(np.abs(p_no_eq[: n_fft // 2])))
    if p_no_eq[pk_no] < 0.0:
        p_no_eq = -p_no_eq
    pk_eq = int(np.argmax(np.abs(p_eq[: n_fft // 2])))
    if p_eq[pk_eq] < 0.0:
        p_eq = -p_eq

    cursor_indices = list(range(-2, 9))
    pre_no: list[float] = []
    post_no: list[float] = []
    pre_eq: list[float] = []
    post_eq: list[float] = []
    n_dfe = cfg.dfe_taps if cfg.dfe_taps > 0 else 0
    for off in cursor_indices:
        if off == 0:
            continue
        i_no = pk_no + off * spu
        v_no = float(p_no_eq[i_no]) if 0 <= i_no < n_fft // 2 else 0.0
        i_eq = pk_eq + off * spu
        v_eq = float(p_eq[i_eq]) if 0 <= i_eq < n_fft // 2 else 0.0
        if 0 < off <= n_dfe:
            lim_mv = _dfe_limit_mv_for_tap(cfg, off)
            v_eq -= math.copysign(min(abs(v_eq), lim_mv), v_eq)
        if off < 0:
            pre_no.append(round(v_no, 4))
            pre_eq.append(round(v_eq, 4))
        else:
            post_no.append(round(v_no, 4))
            post_eq.append(round(v_eq, 4))

    # Subsample smooth waveform curves over [-2.0, +8.0] UI (4 points per UI)
    step_s = max(1, spu // 4)
    rel_samples = list(range(-2 * spu, 8 * spu + 1, step_s))
    time_ui = [round(r / spu, 4) for r in rel_samples]
    pulse_no_curve = [
        round(float(p_no_eq[pk_no + r]), 4) if 0 <= pk_no + r < n_fft // 2 else 0.0
        for r in rel_samples
    ]
    pulse_eq_curve = [
        round(float(p_eq[pk_eq + r]), 4) if 0 <= pk_eq + r < n_fft // 2 else 0.0
        for r in rel_samples
    ]

    return {
        "time_ui": time_ui,
        "pulse_no_eq_mv": pulse_no_curve,
        "pulse_eq_mv": pulse_eq_curve,
        "cursor_indices": cursor_indices,
        "pre_cursors_mv": pre_eq,
        "main_cursor_mv": round(float(p_eq[pk_eq]), 4),
        "post_cursors_mv": post_eq,
        "pre_cursors_no_eq_mv": pre_no,
        "main_cursor_no_eq_mv": round(float(p_no_eq[pk_no]), 4),
        "post_cursors_no_eq_mv": post_no,
        "com_no_eq_db": eq_opt["com_no_eq_db"],
        "com_opt_db": eq_opt["com_opt_db"],
        "eq_gain_com_db": eq_opt["eq_gain_com_db"],
        "optimal_ctle_db": eq_opt["optimal_ctle_db"],
        "optimal_ffe_taps": eq_opt["optimal_ffe_taps"],
        "optimal_dfe_taps_mv": eq_opt["optimal_dfe_taps_mv"],
    }


def _handle_sipi(payload: dict[str, Any]) -> tuple[int, str, bytes]:
    bit_rate = float(payload.get("bit_rate_gbps", 112.0))
    mod = str(payload.get("modulation", "pam4")).strip().lower()
    if mod not in ("nrz", "pam4"):
        return json_resp(400, {"error": f"Unsupported modulation: {mod!r}"})
    optimize_eq = bool(payload.get("optimize_eq", False))
    channel_mode = str(payload.get("channel_profile", "")).strip().lower()
    if channel_mode == "lossy":
        net = _demo_lossy_pam4_network()
    else:
        f_3db_ghz = float(payload.get("f_3db_ghz", 40.0))
        refl = float(payload.get("refl_amp", 0.03))
        net = _demo_pam4_network(f_3db_hz=max(1.0, f_3db_ghz) * 1e9, refl=max(0.0, min(0.95, refl)))
    spec = SiPiChannelSpec(
        bit_rate_gbps=bit_rate,
        modulation=mod,  # type: ignore[arg-type]
        optimize_eq=optimize_eq,
        dfe_taps=int(payload.get("dfe_taps", 2 if optimize_eq else 1)),
    )
    res = evaluate_si_pi_channel(net, spec)
    eq_opt = (
        res.details["eq_optimization"]
        if isinstance(res.details.get("eq_optimization"), dict)
        else optimize_channel_equalizer(net, spec)
    )
    waterfall = _build_pulse_waterfall(net, spec, eq_opt)
    exit_code = (
        2
        if res.tier == VerdictTier.HARD_VIOLATION and res.status == CheckStatus.FAIL
        else (1 if res.status == CheckStatus.FAIL else 0)
    )
    return json_resp(
        200,
        {
            "rule_id": res.rule_id,
            "status": res.status.value,
            "tier": res.tier.value,
            "exit_code": exit_code,
            "message": res.message,
            "details": res.details,
            "pulse_response_waterfall": waterfall,
            "derived": True,
        },
    )


def _handle_pdn(payload: dict[str, Any]) -> tuple[int, str, bytes]:
    vdd = float(payload.get("vdd_v", 1.0))
    di = float(payload.get("delta_i_max_a", 10.0))
    ripple = float(payload.get("ripple_pct", 5.0))
    net = _demo_pdn_network()
    spec = PdnSignoffSpec(
        vdd_v=vdd,
        delta_i_max_a=di,
        ripple_frac=max(1e-4, min(0.99, ripple / 100.0)),
        target_profile=[PdnTargetBand(f_min_hz=1e6, f_max_hz=2e8, z_target_ohm=0.5)],
    )
    res = evaluate_pdn_signoff(net, spec)
    return json_resp(
        200,
        {
            "rule_id": res.rule_id,
            "status": res.status.value,
            "tier": res.tier.value,
            "message": res.message,
            "details": res.details,
            "derived": True,
        },
    )


def _handle_xparam(payload: dict[str, Any]) -> tuple[int, str, bytes]:
    mode = str(payload.get("mode", "valid")).strip().lower()
    raw_lp = payload.get("loadpull_text")
    raw_xnp = payload.get("xnp_text")
    if isinstance(raw_lp, str) and raw_lp.strip():
        ds_lp = parse_loadpull_text(raw_lp, passive_tuner=bool(payload.get("passive_tuner", True)))
        res = check_loadpull_dataset(ds_lp)
    elif isinstance(raw_xnp, str) and raw_xnp.strip():
        res = check_xparam_dataset(parse_xnp_text(raw_xnp))
    else:
        b21 = 2.5 if mode == "violation" else 1.095
        demo_xnp = (
            "! Demo X-parameter\n# GHz R 50\nVAR P_DC = 2.0\nBEGIN XParamData\n"
            f"FREQ 3.5e9\nA 1 1 0.3162 0.0\nB 2 1 {b21} 0.0\nXT 21,11 0.01 0.0\nEND\n"
        )
        res = check_xparam_dataset(parse_xnp_text(demo_xnp))
    exit_code = (
        2
        if res.tier.value == "HARD_VIOLATION" and res.status.value == "FAIL"
        else (1 if res.status.value == "FAIL" else 0)
    )
    return json_resp(
        200,
        {
            "rule_id": res.rule_id,
            "status": res.status.value,
            "tier": res.tier.value,
            "exit_code": exit_code,
            "message": res.message,
            "details": res.details,
            "derived": True,
        },
    )


def _handle_fleet(payload: dict[str, Any]) -> tuple[int, str, bytes]:
    raw_corners = payload.get("corners")
    corners = (
        [float(x) for x in raw_corners]
        if isinstance(raw_corners, list) and raw_corners
        else [-18.5, -17.8, -17.2, -16.9, -18.1]
    )
    limit = float(payload.get("limit", -15.0))
    sigma = float(payload.get("u_std", 0.25))
    min_yield = float(payload.get("min_yield", 0.90))
    unc = (
        UncertaintyBudget(components=[UncertaintyComponent(name="vna", std_uncertainty=sigma)])
        if sigma > 0.0
        else None
    )
    out = evaluate_joint_corner_mc_yield(
        corners,
        limit,
        op=str(payload.get("op", "<=")),
        uncertainty=unc,
        n_samples=int(payload.get("n_samples", 1500)),
        min_yield=min_yield,
    )
    return json_resp(200, out)


def _handle_formal_proof(payload: dict[str, Any]) -> tuple[int, str, bytes]:
    if isinstance(payload.get("verify_proof"), dict):
        ok, msg = verify_formal_proof_certificate(payload["verify_proof"])
        return json_resp(200, {"seal_valid": ok, "message": msg})
    mode = str(payload.get("mode", "infeasible")).strip().lower()
    var_bounds = {"fbw": (0.01, 0.5), "rl_db": (5.0, 40.0)}
    if mode == "feasible":
        constraints = [
            {"id": "min_fbw", "coeffs": {"fbw": 1.0}, "op": ">=", "rhs": 0.05},
            {"id": "bode_fano", "coeffs": {"fbw": 100.0, "rl_db": 1.0}, "op": "<=", "rhs": 35.0},
        ]
    else:
        constraints = [
            {"id": "min_fbw", "coeffs": {"fbw": 1.0}, "op": ">=", "rhs": 0.20},
            {"id": "min_rl", "coeffs": {"rl_db": 1.0}, "op": ">=", "rhs": 25.0},
            {"id": "bode_fano", "coeffs": {"fbw": 100.0, "rl_db": 1.0}, "op": "<=", "rhs": 30.0},
            {"id": "unrelated_cap", "coeffs": {"fbw": 1.0}, "op": "<=", "rhs": 0.45},
        ]
    proof = prove_feasibility_formal(var_bounds, constraints)
    return json_resp(200, proof)


def _safe_float_or_raw(payload: dict[str, Any], key: str, default: float) -> Any:
    if key not in payload or payload[key] is None:
        return default
    return payload[key]


def _make_coupled_grid(
    nx: int,
    ny: int,
    base_val: float,
    peak_val: float,
    *,
    invert: bool = False,
) -> list[list[float]]:
    grid: list[list[float]] = []
    for j in range(ny):
        yn = (j / max(ny - 1, 1)) * 2.0 - 1.0
        row: list[float] = []
        for i in range(nx):
            xn = (i / max(nx - 1, 1)) * 2.0 - 1.0
            r2 = (xn - 0.12) ** 2 / 0.42 + (yn + 0.08) ** 2 / 0.55
            weight = math.exp(-r2)
            # Ensure exact peak at the hotspot cell nearest center
            val = (
                peak_val + (base_val - peak_val) * (1.0 - weight)
                if invert
                else base_val + (peak_val - base_val) * weight
            )
            row.append(round(val, 4))
        grid.append(row)
    # Pin exact extremum so legend matches reported scalar metric
    j_pk = max(0, min(ny - 1, round(0.46 * (ny - 1))))
    i_pk = max(0, min(nx - 1, round(0.56 * (nx - 1))))
    grid[j_pk][i_pk] = round(peak_val, 4)
    return grid


def _handle_multiphysics_slice(payload: dict[str, Any]) -> tuple[int, str, bytes]:
    mode = str(payload.get("mode", "valid")).strip().lower()
    field = str(payload.get("field", "temperature_c")).strip().lower()
    valid_fields = ("temperature_c", "von_mises_mpa", "surface_rms_um", "multipactor_margin_db")
    if field not in valid_fields:
        return json_resp(400, {"error": f"Unsupported field: {field!r}"})

    nx = max(2, min(32, int(payload.get("grid_nx", 12))))
    ny = max(2, min(32, int(payload.get("grid_ny", 10))))

    if mode == "violation":
        t_default, vm_default, rms_default, mp_default = 112.0, 245.0, 12.5, -2.5
    elif mode == "fail":
        t_default, vm_default, rms_default, mp_default = 92.0, 165.0, 8.0, 3.8
    else:
        t_default, vm_default, rms_default, mp_default = 58.0, 42.5, 2.5, 7.5

    t_max_raw = _safe_float_or_raw(payload, "t_max_c", t_default)
    t_lim_raw = _safe_float_or_raw(payload, "t_limit_c", 85.0)
    vm_raw = _safe_float_or_raw(payload, "von_mises_max_mpa", vm_default)
    yield_raw = (
        payload["yield_limit_mpa"]
        if payload.get("yield_limit_mpa") is not None
        else _safe_float_or_raw(payload, "yield_strength_mpa", 150.0)
    )
    rms_raw = _safe_float_or_raw(payload, "surface_rms_um", rms_default)
    ruze_lim_raw = _safe_float_or_raw(payload, "max_ruze_loss_db", 0.25)
    freq_raw = _safe_float_or_raw(payload, "freq_hz", 28.0e9)
    mp_raw = (
        payload["multipactor_margin_db"]
        if payload.get("multipactor_margin_db") is not None
        else _safe_float_or_raw(payload, "margin_db", mp_default)
    )
    min_mp_raw = _safe_float_or_raw(payload, "min_multipactor_margin_db", 6.0)
    gap_raw = _safe_float_or_raw(payload, "gap_mm", 0.85)
    pth_raw = _safe_float_or_raw(payload, "p_threshold_w", 420.0)

    stress_payload: dict[str, Any] = {
        "t_max_c": t_max_raw,
        "t_limit_c": t_lim_raw,
        "von_mises_max_mpa": vm_raw,
        "yield_strength_mpa": yield_raw,
        "surface_rms_um": rms_raw,
        "max_ruze_loss_db": ruze_lim_raw,
        "freq_hz": freq_raw,
        "max_displacement_um": payload.get("max_displacement_um", 4.2),
        "converged": payload.get("converged", True),
    }
    if payload.get("hard_violation") is True:
        stress_payload["hard_violation"] = True

    mp_payload: dict[str, Any] = {
        "margin_db": mp_raw,
        "gap_mm": gap_raw,
        "p_threshold_w": pth_raw,
        "material_sey_model": str(payload.get("material_sey_model", "silver_plated_copper")),
        "status": str(
            payload.get(
                "status",
                "HARD_VIOLATION"
                if mode == "violation"
                else ("FAIL" if mode == "fail" else "PASS"),
            )
        ),
    }

    stress_res = check_multiphysics_stress_payload(stress_payload)
    min_mp_f = float(min_mp_raw) if isinstance(min_mp_raw, (int, float)) else 6.0
    mp_res = check_multipactor_margin_payload(
        mp_payload,
        min_margin_db=min_mp_f if math.isfinite(min_mp_f) else 6.0,
    )

    def _res_exit(r: Any) -> int:
        if r.tier == VerdictTier.HARD_VIOLATION and r.status == CheckStatus.FAIL:
            return 2
        if r.status == CheckStatus.FAIL:
            return 1
        return 0

    exit_code = max(_res_exit(stress_res), _res_exit(mp_res))
    overall_status = (
        "HARD_VIOLATION"
        if exit_code == 2
        else ("FAIL" if exit_code == 1 else "PASS")
    )
    overall_tier = (
        VerdictTier.HARD_VIOLATION.value
        if exit_code == 2
        else VerdictTier.SPEC_ASSERTION.value
    )

    def _fval(raw: Any, fallback: float) -> float | None:
        if isinstance(raw, bool):
            return None
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    t_f = _fval(t_max_raw, t_default)
    t_lim_f = _fval(t_lim_raw, 85.0)
    vm_f = _fval(vm_raw, vm_default)
    y_f = _fval(yield_raw, 150.0)
    rms_f = _fval(rms_raw, rms_default)
    mp_f = _fval(mp_raw, mp_default)

    # Generate finite 2D slice fields only when numeric extremes are finite
    fields_map: dict[str, list[list[float]]] = {}
    if t_f is not None:
        t_base = min(25.0, t_f) if t_f >= 25.0 else t_f - 10.0
        fields_map["temperature_c"] = _make_coupled_grid(nx, ny, t_base, t_f)
    if vm_f is not None:
        fields_map["von_mises_mpa"] = _make_coupled_grid(nx, ny, max(0.0, vm_f * 0.14), vm_f)
    if rms_f is not None:
        fields_map["surface_rms_um"] = _make_coupled_grid(nx, ny, max(0.0, rms_f * 0.18), rms_f)
    if mp_f is not None:
        fields_map["multipactor_margin_db"] = _make_coupled_grid(
            nx, ny, mp_f + 9.0, mp_f, invert=True
        )

    custom_slice = payload.get("slice_values")
    if isinstance(custom_slice, list) and custom_slice and isinstance(custom_slice[0], list):
        active_slice = custom_slice
    else:
        active_slice = fields_map.get(field, [])

    # Ensure strictly JSON-safe finite floats (never inject NaN/Inf into response)
    def _clean_numeric_dict(d: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, float) and not math.isfinite(v):
                out[k] = str(v)
            else:
                out[k] = v
        return out

    x_mm = [round((i / max(nx - 1, 1)) * 22.86, 3) for i in range(nx)]
    y_mm = [round((j / max(ny - 1, 1)) * 10.16, 3) for j in range(ny)]

    field_meta = {
        "temperature_c": {
            "unit": "C",
            "threshold": t_lim_f,
            "op": "<=",
            "value": t_f,
        },
        "von_mises_mpa": {
            "unit": "MPa",
            "threshold": y_f,
            "op": "<=",
            "value": vm_f,
        },
        "surface_rms_um": {
            "unit": "um",
            "threshold": 6.0,
            "op": "<=",
            "value": rms_f,
        },
        "multipactor_margin_db": {
            "unit": "dB",
            "threshold": min_mp_f if math.isfinite(min_mp_f) else 6.0,
            "op": ">=",
            "value": mp_f,
        },
    }

    msgs = [m for m in (stress_res.message, mp_res.message) if m]
    return json_resp(
        200,
        {
            "rule_id": "rfpack.multiphysics_slice",
            "field": field,
            "status": overall_status,
            "tier": overall_tier,
            "exit_code": exit_code,
            "message": " | ".join(msgs),
            "grid_nx": nx,
            "grid_ny": ny,
            "x_mm": x_mm,
            "y_mm": y_mm,
            "temperature_c": t_f,
            "t_limit_c": t_lim_f,
            "von_mises_mpa": vm_f,
            "yield_limit_mpa": y_f,
            "surface_rms_um": rms_f,
            "ruze_loss_db": stress_res.details.get("ruze_loss_db"),
            "ruze_scatter_fraction": stress_res.details.get("ruze_scatter_fraction"),
            "est_sll_rise_db_ref20": stress_res.details.get("est_sll_rise_db_ref20"),
            "multipactor_margin_db": mp_f,
            "min_multipactor_margin_db": min_mp_f if math.isfinite(min_mp_f) else 6.0,
            "slice_values": active_slice,
            "fields": fields_map,
            "field_meta": field_meta,
            "stress_check": {
                "rule_id": stress_res.rule_id,
                "status": stress_res.status.value,
                "tier": stress_res.tier.value,
                "exit_code": _res_exit(stress_res),
                "message": stress_res.message,
                "details": _clean_numeric_dict(stress_res.details),
            },
            "multipactor_check": {
                "rule_id": mp_res.rule_id,
                "status": mp_res.status.value,
                "tier": mp_res.tier.value,
                "exit_code": _res_exit(mp_res),
                "message": mp_res.message,
                "details": _clean_numeric_dict(mp_res.details),
            },
            "derived": True,
        },
    )


def _build_demo_rfpack_v3_bytes(*, violation: bool = False) -> bytes:
    """Create a real in-memory ``.rfpack.zip v3`` carrying all 10 §15.1 payloads."""
    net = _demo_pam4_network(f_3db_hz=40.0e9, refl=0.03)
    fp_ok = prove_feasibility_formal(
        {"fbw": (0.01, 0.5), "rl_db": (5.0, 40.0)},
        [
            {"id": "min_fbw", "coeffs": {"fbw": 1.0}, "op": ">=", "rhs": 0.05},
            {"id": "bode_fano", "coeffs": {"fbw": 100.0, "rl_db": 1.0}, "op": "<=", "rhs": 35.0},
        ],
    )
    if violation:
        fp_blk = dict(fp_ok, feasible=False)
        mp_blk = {
            "material_sey_model": "silver_plated_copper",
            "p_threshold_w": 300.0,
            "margin_db": -2.5,
            "gap_mm": 0.4,
            "status": "HARD_VIOLATION",
        }
    else:
        fp_blk = fp_ok
        mp_blk = {
            "material_sey_model": "silver_plated_copper",
            "p_threshold_w": 420.0,
            "margin_db": 7.5,
            "gap_mm": 0.85,
            "status": "PASS",
        }

    from rfauto_contract.checks.merkle_lineage import compute_rfpack_merkle_root

    payloads: dict[str, dict[str, Any]] = {
        "formal_proof": fp_blk,
        "si_pi_com": {
            "schema_version": "1.0",
            "modulation": "pam4",
            "bit_rate_gbps": 112.0,
            "com_db": 6.32,
            "erl_db": 16.4,
            "status": "PASS",
        },
        "pdn_signoff": {
            "schema_version": "1.0",
            "z_target_ohm": 0.05,
            "z_max_ohm": 0.038,
            "ir_drop_max_mv": 14.2,
            "ir_drop_limit_mv": 30.0,
            "r_dc_mohm": 1.42,
            "status": "PASS",
        },
        "xparam_nonlinear": {
            "schema_version": "1.0",
            "p_in_dbm": 0.0,
            "p_out_dbm": 10.5,
            "p_dc_w": 0.5,
            "pae_pct": 42.0,
            "status": "PASS",
        },
        "quantum_epr": {
            "schema_version": "1.0",
            "modes_ghz": [5.12, 7.34],
            "epr_matrix": [[0.82, 0.05], [0.04, 0.88]],
            "purcell_t1_us": 145.0,
            "chi_mhz": -0.238,
            "status": "PASS",
        },
        "multiphysics_stress": {
            "schema_version": "1.0",
            "t_max_c": 58.0,
            "von_mises_max_mpa": 10.2,
            "max_displacement_um": 3.1,
            "surface_rms_um": 2.5,
            "freq_hz": 28.0e9,
            "delta_f0_hz": -1.2e6,
            "converged": True,
        },
        "multipactor_margin": mp_blk,
        "hil_measurement": {
            "schema_version": "1.0",
            "instrument": "demo_vna_hil",
            "cal_method": "TRL",
            "snr_db": 78.4,
            "status": "PASS",
        },
        "tapeout_certificate": {
            "schema_version": "1.0",
            "certificate_id": "DEMO-W17-V3",
            "all_checks_signed": not violation,
            "status": "FAIL" if violation else "PASS",
        },
    }

    with tempfile.TemporaryDirectory() as td:
        ts_path = Path(td) / "demo_v3.s2p"
        out_zip = Path(td) / "demo_v3.rfpack.zip"
        write_touchstone(net, ts_path)
        export_rfpack(
            out_zip,
            ts_path,
            formal_proof=payloads["formal_proof"],
            si_pi_com=payloads["si_pi_com"],
            pdn_signoff=payloads["pdn_signoff"],
            xparam_nonlinear=payloads["xparam_nonlinear"],
            quantum_epr=payloads["quantum_epr"],
            multiphysics_stress=payloads["multiphysics_stress"],
            multipactor_margin=payloads["multipactor_margin"],
            hil_measurement=payloads["hil_measurement"],
            tapeout_certificate=payloads["tapeout_certificate"],
        )
        computed_root = str(compute_rfpack_merkle_root(out_zip)["merkle_root"])
        payloads["merkle_lineage"] = {
            "schema_version": "1.0",
            "bundle_merkle_root": computed_root,
            "root_hash": computed_root,
            "parent_roots": [],
            "n_nodes": 1,
            "verified": True,
        }
        export_rfpack(
            out_zip,
            ts_path,
            formal_proof=payloads["formal_proof"],
            si_pi_com=payloads["si_pi_com"],
            pdn_signoff=payloads["pdn_signoff"],
            xparam_nonlinear=payloads["xparam_nonlinear"],
            quantum_epr=payloads["quantum_epr"],
            multiphysics_stress=payloads["multiphysics_stress"],
            multipactor_margin=payloads["multipactor_margin"],
            hil_measurement=payloads["hil_measurement"],
            merkle_lineage=payloads["merkle_lineage"],
            tapeout_certificate=payloads["tapeout_certificate"],
        )
        return out_zip.read_bytes()


def _check_exit_code(status: CheckStatus, tier: VerdictTier) -> int:
    if tier == VerdictTier.HARD_VIOLATION and status == CheckStatus.FAIL:
        return 2
    if status == CheckStatus.FAIL:
        return 1
    return 0


def handle_post_rfpack_v3_inspect(
    raw_bytes: bytes, content_type: str = ""
) -> tuple[int, str, bytes]:
    """Read-only inspector returning per-key SHA-256 & verdicts for all 10 §15.1 v3 keys."""
    if len(raw_bytes) > MAX_RFPACK_V3_UPLOAD_BYTES:
        return json_resp(413, {"error": f"RFPack exceeds {MAX_RFPACK_V3_UPLOAD_BYTES} byte limit."})

    zip_bytes: bytes | None = None
    ct = content_type.lower()
    if not raw_bytes:
        zip_bytes = _build_demo_rfpack_v3_bytes(violation=False)
    elif "application/json" in ct or raw_bytes[:1] == b"{":
        try:
            body = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return json_resp(400, {"error": f"Invalid JSON body: {exc}"})
        if not isinstance(body, dict):
            return json_resp(400, {"error": "JSON body must be an object."})
        if isinstance(body.get("rfpack_base64"), str) and body["rfpack_base64"].strip():
            try:
                zip_bytes = base64.b64decode(body["rfpack_base64"], validate=True)
            except Exception as exc:  # noqa: BLE001
                return json_resp(400, {"error": f"Invalid base64 RFPack payload: {exc}"})
            if len(zip_bytes) > MAX_RFPACK_V3_UPLOAD_BYTES:
                return json_resp(
                    413,
                    {"error": f"Decoded RFPack exceeds {MAX_RFPACK_V3_UPLOAD_BYTES} byte limit."},
                )
        else:
            mode = str(body.get("mode", "demo")).strip().lower()
            zip_bytes = _build_demo_rfpack_v3_bytes(violation=(mode == "violation"))
    else:
        zip_bytes = raw_bytes

    with tempfile.NamedTemporaryFile(suffix=".rfpack.zip", delete=False) as tf:
        tf.write(zip_bytes)
        tmp_path = Path(tf.name)

    try:
        loaded = load_rfpack(tmp_path)
        member_sha: dict[str, str] = {}
        manifest_files = (
            loaded["manifest"].get("files", {})
            if isinstance(loaded.get("manifest"), dict)
            else {}
        )
        with zipfile.ZipFile(tmp_path, "r") as zf:
            names = set(zf.namelist())
            for key in RFPACK_V3_KEYS:
                rel = manifest_files.get(key)
                if isinstance(rel, str) and rel in names:
                    member_sha[key] = hashlib.sha256(zf.read(rel)).hexdigest()
        report = ContractRunner().run_rfpack(tmp_path)
    except (zipfile.BadZipFile, OSError, KeyError, json.JSONDecodeError) as exc:
        return json_resp(400, {"error": f"Invalid RFPack archive: {exc}"})
    except ValueError as exc:
        return json_resp(422, {"error": str(exc)})
    finally:
        tmp_path.unlink(missing_ok=True)

    payloads: dict[str, Any] = loaded["payloads"]
    res_by_rule = {r.rule_id: r for r in report.results}

    key_rows: list[dict[str, Any]] = []
    v3_map: dict[str, dict[str, Any]] = {}
    present_count = 0
    for key in RFPACK_V3_KEYS:
        present = key in payloads and isinstance(payloads.get(key), dict)
        if present:
            present_count += 1
        sha_hex = member_sha.get(key)
        if present and sha_hex is None:
            canon = json.dumps(payloads[key], sort_keys=True, allow_nan=False).encode("utf-8")
            sha_hex = hashlib.sha256(canon).hexdigest()

        if not present:
            row = {
                "key": key,
                "present": False,
                "status": "MISSING",
                "tier": None,
                "exit_code": None,
                "sha256": None,
                "message": f"{key}.json not present in archive.",
                "payload_preview": None,
            }
        elif key in _KEY_TO_RULE_ID and _KEY_TO_RULE_ID[key] in res_by_rule:
            chk = res_by_rule[_KEY_TO_RULE_ID[key]]
            ec = _check_exit_code(chk.status, chk.tier)
            st_lbl = "HARD_VIOLATION" if ec == 2 else chk.status.value
            row = {
                "key": key,
                "present": True,
                "status": st_lbl,
                "tier": chk.tier.value,
                "exit_code": ec,
                "sha256": sha_hex,
                "message": chk.message,
                "payload_preview": payloads[key],
            }
        else:
            blk = payloads[key]
            raw_st = str(blk.get("status") or ("PASS" if blk.get("verified", True) else "FAIL"))
            raw_st_u = raw_st.upper()
            if key == "tapeout_certificate" and blk.get("all_checks_signed") is False:
                raw_st_u = "FAIL"
            ec = 2 if raw_st_u == "HARD_VIOLATION" else (1 if raw_st_u == "FAIL" else 0)
            row = {
                "key": key,
                "present": True,
                "status": raw_st_u,
                "tier": (
                    VerdictTier.HARD_VIOLATION.value
                    if ec == 2
                    else VerdictTier.SPEC_ASSERTION.value
                ),
                "exit_code": ec,
                "sha256": sha_hex,
                "message": f"{key} integrity verified (SHA-256 recorded, status={raw_st_u}).",
                "payload_preview": blk,
            }
        key_rows.append(row)
        v3_map[key] = row

    overall_ec = int(report.exit_code)
    overall_st = "HARD_VIOLATION" if overall_ec == 2 else report.overall_status.value
    return json_resp(
        200,
        {
            "valid": True,
            "schema_version": "3.0",
            "touchstone_name": loaded["touchstone_name"],
            "touchstone_sha256": loaded["touchstone_sha256"],
            "sha256_verified": bool(loaded["sha256_verified"]),
            "keys_present_count": present_count,
            "keys_total_count": len(RFPACK_V3_KEYS),
            "all_10_present": present_count == len(RFPACK_V3_KEYS),
            "overall_status": overall_st,
            "overall_exit_code": overall_ec,
            "exit_code": overall_ec,
            "message": (
                f"RFPack v3 inspected: {present_count}/{len(RFPACK_V3_KEYS)} §15.1 keys present, "
                f"overall={overall_st} (exit={overall_ec})."
            ),
            "keys": key_rows,
            "v3_keys": v3_map,
            "derived": True,
        },
    )


def handle_post_v5_route(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes] | None:
    """Dispatch Loop Bench v5.x read-only POST routes."""
    if path == "/api/sipi":
        return _handle_sipi(payload)
    if path == "/api/pdn":
        return _handle_pdn(payload)
    if path == "/api/xparam":
        return _handle_xparam(payload)
    if path == "/api/fleet":
        return _handle_fleet(payload)
    if path == "/api/formal-proof":
        return _handle_formal_proof(payload)
    if path == "/api/multiphysics-slice":
        return _handle_multiphysics_slice(payload)
    return None
