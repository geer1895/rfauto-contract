"""Wave W7 tests: simplified PAM4 COM/ERL, PDN signoff & .rfpack.zip v2 hard blocks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks.pdn_signoff import (
    PdnSignoffSpec,
    PdnTargetBand,
    evaluate_pdn_signoff,
)
from rfauto_contract.checks.si_pi_channel import (
    SiPiChannelSpec,
    compute_effective_return_loss_db,
    evaluate_si_pi_channel,
)
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import ContractSpec, NetworkData
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.rfpack import export_rfpack, load_rfpack
from rfauto_contract.io.touchstone import write_touchstone


def _make_pam4_channel(
    freqs: np.ndarray, *, f_3db_hz: float, refl_amp: float = 0.03
) -> NetworkData:
    s_jw = 1j * 2.0 * math.pi * freqs
    w_c = 2.0 * math.pi * f_3db_hz
    h = (1.0 - refl_amp) * np.exp(-s_jw * 30e-12) / (1.0 + s_jw / w_c)
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = h
    s[:, 0, 0] = s[:, 1, 1] = refl_amp * np.exp(-s_jw * 60e-12)
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([50.0, 50.0], dtype=np.complex128))


def _make_pdn_2port(
    freqs: np.ndarray,
    *,
    c_bulk: float = 100e-6,
    esr_bulk: float = 0.008,
    l_bulk: float = 0.5e-9,
    c_dec: float = 10e-9,
    esr_dec: float = 0.02,
    l_dec: float = 0.4e-9,
    z0: float = 50.0,
    active_gain: float = 1.0,
) -> NetworkData:
    """Shunt-Thru 2-port PDN from two parallel RLC branches (creates anti-resonance peak)."""
    s_jw = 1j * 2.0 * math.pi * freqs
    z_b = esr_bulk + s_jw * l_bulk + 1.0 / (s_jw * c_bulk)
    z_d = esr_dec + s_jw * l_dec + 1.0 / (s_jw * c_dec)
    z_pdn = 1.0 / (1.0 / z_b + 1.0 / z_d)
    den = 2.0 * z_pdn + z0
    s = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = active_gain * (2.0 * z_pdn / den)
    s[:, 0, 0] = s[:, 1, 1] = -z0 / den
    return NetworkData(freq_hz=freqs, s=s, z0=np.array([z0, z0], dtype=np.complex128))


def test_w7_pam4_com_erl() -> None:
    assert __version__ == "1.10.0"
    freqs_112 = np.linspace(0.0, 40.0e9, 401)
    good_ch = _make_pam4_channel(freqs_112, f_3db_hz=45.0e9, refl_amp=0.02)
    bad_ch = _make_pam4_channel(freqs_112, f_3db_hz=6.0e9, refl_amp=0.45)

    r_good = evaluate_si_pi_channel(
        good_ch,
        SiPiChannelSpec(
            bit_rate_gbps=112.0,
            modulation="pam4",
            v_swing_v=1.2,
            rise_time_ps=5.0,
            ctle_presets_db=[0.0, 3.0, 6.0],
            dfe_taps=2,
            min_eye_height_mv=100.0,
            min_eye_width_ui=0.25,
            min_com_db=3.0,
            min_erl_db=15.0,
        ),
    )
    assert r_good.status == CheckStatus.PASS, r_good.message
    assert r_good.details["nyquist_ghz"] == 28.0
    assert len(r_good.details["eye_heights_mv"]) == 3
    assert r_good.details["com_db"] >= 3.0
    assert r_good.details["erl_db"] >= 15.0
    assert r_good.details["crosstalk_included"] is False
    assert r_good.details["approximation"] == "simplified_analytical_com_erl"
    json.dumps(r_good.details, allow_nan=False)

    r_bad = evaluate_si_pi_channel(
        bad_ch,
        SiPiChannelSpec(
            bit_rate_gbps=112.0,
            modulation="pam4",
            rise_time_ps=5.0,
            min_com_db=3.0,
            min_erl_db=12.0,
        ),
    )
    assert r_bad.status == CheckStatus.FAIL
    assert r_bad.details["erl_db"] < 12.0

    erl_good = compute_effective_return_loss_db(freqs_112, good_ch.s[:, 0, 0], baud_rate_gbaud=56.0)
    erl_bad = compute_effective_return_loss_db(freqs_112, bad_ch.s[:, 0, 0], baud_rate_gbaud=56.0)
    assert erl_good > erl_bad + 10.0

    r_oos = evaluate_si_pi_channel(
        good_ch,
        SiPiChannelSpec(bit_rate_gbps=224.0, modulation="pam4"),
    )
    assert r_oos.status == CheckStatus.OUT_OF_SCOPE


def test_w7_pdn_target_and_antiresonance(tmp_path: Path) -> None:
    freqs = np.logspace(6.0, 9.0, 301)  # 1 MHz .. 1 GHz
    pdn_net = _make_pdn_2port(freqs)

    r_oos = evaluate_pdn_signoff(pdn_net, PdnSignoffSpec())
    assert r_oos.status == CheckStatus.OUT_OF_SCOPE

    r_pass = evaluate_pdn_signoff(
        pdn_net,
        PdnSignoffSpec(vdd_v=1.0, ripple_frac=0.05, delta_i_max_a=0.02),
    )
    assert r_pass.status == CheckStatus.PASS, r_pass.message
    assert r_pass.details["mode_used"] == "shunt_thru_z21"
    assert r_pass.details["anti_resonance_count"] >= 1
    assert r_pass.details["margin_ohm"] > 0.0

    r_fail = evaluate_pdn_signoff(
        pdn_net,
        PdnSignoffSpec(
            vdd_v=1.0,
            ripple_frac=0.03,
            delta_i_max_a=1.0,
            target_profile=[PdnTargetBand(f_min_hz=1e6, f_max_hz=1e8, z_target_ohm=0.02)],
        ),
    )
    assert r_fail.status == CheckStatus.FAIL
    assert r_fail.details["margin_ohm"] < 0.0
    assert r_fail.details["anti_resonances_exceeded"] >= 1
    assert r_fail.remediation_hint is not None

    pdn_bad = _make_pdn_2port(freqs, active_gain=2.0)
    r_hard = evaluate_pdn_signoff(
        pdn_bad,
        PdnSignoffSpec(vdd_v=1.0, ripple_frac=0.05, delta_i_max_a=1.0),
    )
    assert r_hard.tier == VerdictTier.HARD_VIOLATION
    assert r_hard.status == CheckStatus.FAIL

    p_bad = write_touchstone(pdn_bad, tmp_path / "pdn_bad.s2p")
    cli_hard = CliRunner().invoke(
        app, ["pdn", str(p_bad), "--vdd-v", "1.0", "--delta-i-max-a", "1.0", "--json"]
    )
    assert cli_hard.exit_code == 2

    p_ok = write_touchstone(pdn_net, tmp_path / "pdn_ok.s2p")
    out_j = tmp_path / "pdn_signoff.json"
    cli_ok = CliRunner().invoke(
        app,
        [
            "pdn",
            str(p_ok),
            "--vdd-v",
            "1.0",
            "--ripple-frac",
            "0.05",
            "--delta-i-max-a",
            "0.02",
            "--out",
            str(out_j),
            "--json",
        ],
    )
    assert cli_ok.exit_code == 0, cli_ok.output
    assert json.loads(out_j.read_text(encoding="utf-8"))["status"] == "PASS"

    spec = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "PDN Spec",
            "device": {"passive": True, "reciprocal": True, "num_ports": 2},
            "forensics": {"check_causality": False},
            "pdn": {"vdd_v": 1.0, "ripple_frac": 0.05, "delta_i_max_a": 0.02},
        }
    )
    rep = ContractRunner().run_in_memory(spec, nominal=pdn_net)
    assert any(
        r.rule_id == "checks.pdn.signoff" and r.status == CheckStatus.PASS
        for r in rep.results
    )


def test_w7_rfpack_v2_payload_checks_and_hard_blocks(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 41)
    net = _make_pam4_channel(freqs, f_3db_hz=20e9, refl_amp=0.02)
    net = NetworkData(freq_hz=net.freq_hz, s=net.s * 0.95, z0=net.z0)
    ts_p = write_touchstone(net, tmp_path / "nom.s2p")

    z_inv = export_rfpack(
        tmp_path / "inv.rfpack.zip",
        ts_p,
        mesh_quality={"n_inverted": 3, "min_quality": 0.1},
    )
    loaded = load_rfpack(z_inv)
    assert loaded["manifest"]["schema_version"] == "1.0"
    rep_inv = ContractRunner().run_rfpack(z_inv)
    assert rep_inv.exit_code == 2
    assert any(
        r.rule_id == "rfpack.mesh_quality" and r.tier == VerdictTier.HARD_VIOLATION
        for r in rep_inv.results
    )

    z_ff = export_rfpack(
        tmp_path / "ff.rfpack.zip",
        ts_p,
        farfield={"radiation_efficiency": 1.15},
    )
    rep_ff = ContractRunner().run_rfpack(z_ff)
    assert rep_ff.exit_code == 2
    assert any(
        r.rule_id == "rfpack.farfield" and r.tier == VerdictTier.HARD_VIOLATION
        for r in rep_ff.results
    )

    z_td = export_rfpack(
        tmp_path / "td.rfpack.zip",
        ts_p,
        thermal_drift={"converged": False, "t_max_c": 95.0},
    )
    rep_td = ContractRunner().run_rfpack(z_td)
    assert rep_td.exit_code == 1
    assert any(
        r.rule_id == "rfpack.thermal_drift" and r.status == CheckStatus.FAIL
        for r in rep_td.results
    )

    z_cp = export_rfpack(
        tmp_path / "cp_bad.rfpack.zip",
        ts_p,
        calibration_profile={
            "er_nominal": -1.0,
            "tan_delta_nominal": 0.002,
            "profile_version": "1",
        },
    )
    rep_cp = ContractRunner().run_rfpack(z_cp)
    assert rep_cp.exit_code == 1
    assert any(
        r.rule_id == "rfpack.calibration_profile" and r.status == CheckStatus.FAIL
        for r in rep_cp.results
    )

    z_cp_td = export_rfpack(
        tmp_path / "cp_bad_td.rfpack.zip",
        ts_p,
        calibration_profile={
            "er_nominal": 3.48,
            "tan_delta_nominal": -0.01,
            "profile_version": "1.0",
        },
    )
    assert ContractRunner().run_rfpack(z_cp_td).exit_code == 1

    z_cp_nover = export_rfpack(
        tmp_path / "cp_nover.rfpack.zip",
        ts_p,
        calibration_profile={"er_nominal": 3.48},
    )
    assert ContractRunner().run_rfpack(z_cp_nover).exit_code == 1

    z_cp_w1 = export_rfpack(
        tmp_path / "cp_w1.rfpack.zip",
        ts_p,
        calibration_profile={
            "schema_version": "1.0",
            "profile_id": "ro4350b_w1",
            "profile_version": "1.0",
            "substrate_name": "RO4350B",
            "er_nominal": 3.48,
            "derived": True,
        },
    )
    rep_cp_w1 = ContractRunner().run_rfpack(z_cp_w1)
    assert rep_cp_w1.exit_code == 0
    cp_w1_res = next(r for r in rep_cp_w1.results if r.rule_id == "rfpack.calibration_profile")
    assert cp_w1_res.status == CheckStatus.PASS
    assert "tan_delta_nominal not provided" in cp_w1_res.message
