"""Wave W16 tests: joint CTLE+FFE+DFE equalizer optimization & multi-aggressor FEXT/NEXT."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rfauto_contract import __version__
from rfauto_contract.checks.si_pi_channel import (
    SiPiChannelSpec,
    evaluate_multi_aggressor_crosstalk,
    evaluate_si_pi_channel,
    optimize_channel_equalizer,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations import mcp_server
from rfauto_contract.io import write_touchstone
from rfauto_contract.services.catalog import RuleCatalogService

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_lossy_112g_channel(il_28g_db: float = 20.0) -> NetworkData:
    freqs = np.linspace(0.25e9, 60.0e9, 240)
    # Causal skin-effect + dielectric loss model giving il_28g_db at 28 GHz (112G PAM4 Nyquist)
    f_ref = 28.0e9
    alpha = (il_28g_db / 20.0) * math.log(10.0) * np.sqrt(freqs / f_ref)
    # Minimum-phase-like dispersion + 120 ps group delay
    beta = 2.0 * math.pi * freqs * 120.0e-12 + 0.15 * alpha
    s21 = np.exp(-alpha - 1j * beta)
    s11 = 0.05 * np.exp(-1j * 2.0 * math.pi * freqs * 20.0e-12)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s[:, 1, 1] = s11
    s[:, 1, 0] = s[:, 0, 1] = s21
    return NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.array([50.0, 50.0], dtype=np.complex128),
        name="lossy_112g_pam4",
    )


def _make_flat_aggressor(gain_db: float, freqs: np.ndarray, name: str) -> NetworkData:
    mag = 10.0 ** (gain_db / 20.0)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = mag * np.exp(-1j * 2.0 * math.pi * freqs * 40.0e-12)
    return NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.array([50.0, 50.0], dtype=np.complex128),
        name=name,
    )


def test_joint_equalizer_optimizer_improves_lossy_112g_pam4() -> None:
    chan = _make_lossy_112g_channel(il_28g_db=20.0)
    spec = SiPiChannelSpec(
        bit_rate_gbps=112.0,
        modulation="pam4",
        v_swing_v=0.8,
        rise_time_ps=8.0,
        dfe_taps=4,
        dfe_tap_limits_v=[0.08, 0.04, 0.02, 0.015],
        optimize_eq=True,
        min_eye_height_mv=5.0,
        min_eye_width_ui=0.05,
        min_com_snr_db=0.0,
    )
    opt = optimize_channel_equalizer(chan, spec)
    assert opt["eq_gain_com_db"] > 2.0, f"Expected > +2 dB COM gain, got {opt}"
    assert opt["pda_eye_opt_mv"] >= opt["pda_eye_no_eq_mv"]
    assert opt["ffe_l1_norm"] <= 1.0 + 1e-12
    assert len(opt["optimal_ffe_taps"]) == 3
    assert opt["optimal_ffe_taps"][1] > 0.0
    assert len(opt["optimal_dfe_taps_mv"]) == 4
    for j, (tap_mv, lim_v) in enumerate(
        zip(opt["optimal_dfe_taps_mv"], spec.dfe_tap_limits_v or [], strict=True)
    ):
        assert abs(tap_mv) <= lim_v * 1000.0 + 1e-9, f"DFE tap {j} exceeded limit"
    json.dumps(opt, allow_nan=False)

    res = evaluate_si_pi_channel(chan, spec)
    assert res.details["eq_optimization"] is not None
    assert res.details["optimal_ctle_db"] == opt["optimal_ctle_db"]
    assert res.details["eq_gain_com_db"] == opt["eq_gain_com_db"]


def test_multi_aggressor_fext_next_power_sum_fail_and_hard_violation(tmp_path: Path) -> None:
    chan = _make_lossy_112g_channel(il_28g_db=8.0)
    freqs = chan.freq_hz

    # 1. Exact power-sum scaling: 2 identical -25 dB FEXT aggressors -> +3.0103 dB & sqrt(2) ICN
    agg1 = _make_flat_aggressor(-25.0, freqs, "fext_1")
    agg2 = _make_flat_aggressor(-25.0, freqs, "fext_2")
    x1 = evaluate_multi_aggressor_crosstalk(
        [agg1], [], bit_rate_gbps=112.0, modulation="pam4", thru_nyq_mag_db=-8.0
    )
    x2 = evaluate_multi_aggressor_crosstalk(
        [agg1, agg2], [], bit_rate_gbps=112.0, modulation="pam4", thru_nyq_mag_db=-8.0
    )
    assert not x1["hard_violation"] and not x2["hard_violation"]
    assert math.isclose(
        x2["ps_fext_nyq_db"] - x1["ps_fext_nyq_db"], 10.0 * math.log10(2.0), abs_tol=1e-5
    )
    assert math.isclose(
        x2["icn_total_mv"] / x1["icn_total_mv"], math.sqrt(2.0), rel_tol=1e-5
    )
    assert math.isclose(x2["icr_nyq_db"], -8.0 - x2["ps_fext_nyq_db"], abs_tol=1e-5)

    # 2. Strong crosstalk degrades COM & eye height and turns PASS -> FAIL (exit_code == 1)
    base_spec = SiPiChannelSpec(
        bit_rate_gbps=112.0,
        modulation="pam4",
        v_swing_v=0.8,
        rise_time_ps=8.0,
        ctle_boost_db=4.0,
        dfe_taps=2,
        min_eye_height_mv=10.0,
        min_eye_width_ui=0.10,
        min_com_snr_db=3.0,
        min_com_db=3.0,
    )
    res_clean = evaluate_si_pi_channel(chan, base_spec)
    strong_fext = [_make_flat_aggressor(-15.0, freqs, f"sf_{i}") for i in range(2)]
    strong_next = [_make_flat_aggressor(-15.0, freqs, f"sn_{i}") for i in range(1)]
    res_xtalk = evaluate_si_pi_channel(
        chan, base_spec, fext_aggressors=strong_fext, next_aggressors=strong_next
    )
    assert res_xtalk.details["crosstalk_included"] is True
    assert res_xtalk.details["com_db"] < res_clean.details["com_db"]
    assert res_xtalk.details["eye_height_mv"] < res_clean.details["eye_height_mv"]
    assert res_xtalk.details["icn_total_mv"] > 0.0
    assert res_xtalk.status == CheckStatus.FAIL

    # 3. Non-passive aggressor (|S21| = 1.3) -> HARD_VIOLATION (exit_code == 2), zero clamping
    bad_agg = _make_flat_aggressor(20.0 * math.log10(1.3), freqs, "active_bad")
    res_hv = evaluate_si_pi_channel(chan, base_spec, fext_aggressors=[bad_agg])
    assert res_hv.tier == VerdictTier.HARD_VIOLATION
    assert res_hv.status == CheckStatus.FAIL

    # MCP pass-through verification
    thru_p = write_touchstone(chan, tmp_path / "thru.s2p")
    bad_p = write_touchstone(bad_agg, tmp_path / "bad.s2p")
    mcp_hv = mcp_server.rf_audit_si_pi_channel(
        str(thru_p), bit_rate_gbps=112.0, modulation="pam4", fext_paths=[str(bad_p)]
    )
    assert mcp_hv["exit_code"] == 2 and mcp_hv["is_error"] is True


def test_w16_invariants_and_version_sync() -> None:
    assert __version__ == "3.0.0rc1"
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 62
    assert cat["core_rf_count"] == 52
    assert cat["rf_system_count"] == 10
    assert cat["metrics_count"] == 26
    assert cat["pareto_count"] == 27
    s1 = (_REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (_REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert s1 == s2 and hashlib.sha256(s1).hexdigest()
