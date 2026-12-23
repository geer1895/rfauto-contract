"""Loop Bench v5.0 read-only routes: sipi, pdn, xparam, fleet, formal-proof."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from rfauto_contract.checks.pdn_signoff import (
    PdnSignoffSpec,
    PdnTargetBand,
    evaluate_pdn_signoff,
)
from rfauto_contract.checks.si_pi_channel import SiPiChannelSpec, evaluate_si_pi_channel
from rfauto_contract.checks.uncertainty import (
    UncertaintyBudget,
    UncertaintyComponent,
    evaluate_joint_corner_mc_yield,
)
from rfauto_contract.checks.xparam_forensics import check_loadpull_dataset, check_xparam_dataset
from rfauto_contract.core.models import NetworkData
from rfauto_contract.io.xparam_xnp import parse_loadpull_text, parse_xnp_text
from rfauto_contract.services.broadband_synthesis import (
    prove_feasibility_formal,
    verify_formal_proof_certificate,
)
from rfauto_contract.web.routes.common import json_resp


def _demo_pam4_network(f_3db_hz: float = 40.0e9, refl: float = 0.03) -> NetworkData:
    freqs = np.linspace(0.0, 40.0e9, 201)
    s_jw = 1j * 2.0 * math.pi * freqs
    h = 0.96 * np.exp(-s_jw * 25e-12) / (1.0 + s_jw / (2.0 * math.pi * f_3db_hz))
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = h
    s[:, 0, 0] = s[:, 1, 1] = refl * np.exp(-s_jw * 50e-12)
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0]), name="demo_112g_pam4")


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


def _handle_sipi(payload: dict[str, Any]) -> tuple[int, str, bytes]:
    bit_rate = float(payload.get("bit_rate_gbps", 112.0))
    mod = str(payload.get("modulation", "pam4")).strip().lower()
    if mod not in ("nrz", "pam4"):
        return json_resp(400, {"error": f"Unsupported modulation: {mod!r}"})
    f_3db_ghz = float(payload.get("f_3db_ghz", 40.0))
    refl = float(payload.get("refl_amp", 0.03))
    net = _demo_pam4_network(f_3db_hz=max(1.0, f_3db_ghz) * 1e9, refl=max(0.0, min(0.95, refl)))
    res = evaluate_si_pi_channel(
        net,
        SiPiChannelSpec(bit_rate_gbps=bit_rate, modulation=mod),  # type: ignore[arg-type]
    )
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
    exit_code = 2 if res.tier.value == "HARD_VIOLATION" and res.status.value == "FAIL" else (
        1 if res.status.value == "FAIL" else 0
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


def handle_post_v5_route(path: str, payload: dict[str, Any]) -> tuple[int, str, bytes] | None:
    """Dispatch Loop Bench v5.0 read-only POST routes."""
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
    return None
