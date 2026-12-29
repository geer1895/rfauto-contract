"""Wave 4B Finding B regression tests: diagnose_network partial/ignored measured_mask.

Verifies Constitution v3.4 rule 6 ("missing evidence != zero violation"):
when measured_mask is partial (2D (3,3) missing S12) or invalid/ignored (3D (F,3,3)),
diagnose_network must never emit overall_status=PASS, exit_code==0, or
credibility_states.signoff_eligible=True, and must remain invariant under arbitrary
unmeasured placeholder perturbations (0 vs 999+123j).
"""

from __future__ import annotations

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.touchstone import write_touchstone
from rfauto_contract.services.diagnosis import diagnose_network


def _wilkinson_3port(n_freqs: int = 21) -> NetworkData:
    """Ideal matched lossless-like 3-port Wilkinson power divider at 50 Ohm."""
    freqs = np.linspace(1.0e9, 3.0e9, n_freqs)
    inv_sqrt2 = 1.0 / np.sqrt(2.0) * 0.99  # slight loss to stay strictly inside unit ball
    # Linear phase delay so causality/TDR see a physically plausible passive network.
    phase = np.exp(-1j * 2.0 * np.pi * freqs * 100e-12)
    s = np.zeros((n_freqs, 3, 3), dtype=np.complex128)
    s[:, 1, 0] = inv_sqrt2 * phase
    s[:, 0, 1] = inv_sqrt2 * phase
    s[:, 2, 0] = inv_sqrt2 * phase
    s[:, 0, 2] = inv_sqrt2 * phase
    return NetworkData(
        freq_hz=freqs,
        s=s,
        z0=np.full(3, 50.0 + 0.0j, dtype=np.complex128),
        name="wilkinson_3p",
    )


def _assert_not_falsely_certified(rep, *, expected_blocking_substr: str | None = None) -> None:
    assert rep.overall_status != CheckStatus.PASS, f"unexpected PASS: {rep.overall_status}"
    assert rep.exit_code != 0, f"unexpected exit_code=0 for status={rep.overall_status}"

    assert "credibility_states" in rep.metadata, "missing metadata['credibility_states']"
    cred = rep.metadata["credibility_states"]
    assert cred["execution_success"] is True
    assert cred["evidence_complete"] is False
    assert cred["physics_verified"] is False
    assert cred["spec_satisfied"] is None
    assert cred["eligible_for_ranking"] is False
    assert cred["signoff_eligible"] is False
    assert isinstance(cred["blocking_reasons"], list) and len(cred["blocking_reasons"]) > 0
    if expected_blocking_substr is not None:
        assert any(expected_blocking_substr in r for r in cred["blocking_reasons"]), (
            f"expected {expected_blocking_substr!r} in {cred['blocking_reasons']}"
        )


@pytest.mark.parametrize("placeholder", [0.0 + 0.0j, 999.0 + 123.0j])
def test_wilkinson_2d_partial_mask_s12_never_passes(placeholder: complex) -> None:
    base = _wilkinson_3port(n_freqs=21)
    mask_2d = np.ones((3, 3), dtype=bool)
    mask_2d[0, 1] = False  # S12 unmeasured

    s_mod = base.s.copy()
    s_mod[:, 0, 1] = placeholder
    net = NetworkData(freq_hz=base.freq_hz, s=s_mod, z0=base.z0, name="wilkinson_s12_masked")

    rep = diagnose_network(net, origin="em_simulation", measured_mask=mask_2d)
    assert rep.overall_status == CheckStatus.OUT_OF_SCOPE
    _assert_not_falsely_certified(rep, expected_blocking_substr="partial")


@pytest.mark.parametrize("placeholder", [0.0 + 0.0j, 999.0 + 123.0j])
def test_wilkinson_3d_mask_s12_ignored_never_passes(placeholder: complex) -> None:
    base = _wilkinson_3port(n_freqs=21)
    mask_3d = np.ones((21, 3, 3), dtype=bool)
    mask_3d[:, 0, 1] = False  # invalid 3D mask shape triggers measured_mask_ignored

    s_mod = base.s.copy()
    s_mod[:, 0, 1] = placeholder
    net = NetworkData(freq_hz=base.freq_hz, s=s_mod, z0=base.z0, name="wilkinson_3d_mask")

    rep = diagnose_network(net, origin="em_simulation", measured_mask=mask_3d)
    assert rep.overall_status in (CheckStatus.OUT_OF_SCOPE, CheckStatus.WARN)
    _assert_not_falsely_certified(rep, expected_blocking_substr="mask_ignored")


def test_wilkinson_unmeasured_placeholder_perturbation_metamorphic() -> None:
    base = _wilkinson_3port(n_freqs=21)
    mask_2d = np.ones((3, 3), dtype=bool)
    mask_2d[0, 1] = False

    s_zero = base.s.copy()
    s_zero[:, 0, 1] = 0.0 + 0.0j
    s_huge = base.s.copy()
    s_huge[:, 0, 1] = 999.0 + 123.0j

    rep_zero = diagnose_network(
        NetworkData(freq_hz=base.freq_hz, s=s_zero, z0=base.z0),
        origin="em_simulation",
        measured_mask=mask_2d,
    )
    rep_huge = diagnose_network(
        NetworkData(freq_hz=base.freq_hz, s=s_huge, z0=base.z0),
        origin="em_simulation",
        measured_mask=mask_2d,
    )

    assert rep_zero.overall_status == rep_huge.overall_status == CheckStatus.OUT_OF_SCOPE
    assert rep_zero.exit_code == rep_huge.exit_code
    assert rep_zero.exit_code != 0
    for rep in (rep_zero, rep_huge):
        cred = rep.metadata["credibility_states"]
        assert cred["evidence_complete"] is False
        assert cred["physics_verified"] is False
        assert cred["eligible_for_ranking"] is False
        assert cred["signoff_eligible"] is False

    # Core masked passivity verdict must be identical across placeholder values.
    pas_z = next(r for r in rep_zero.results if r.rule_id == "checks.forensics.passivity")
    pas_h = next(r for r in rep_huge.results if r.rule_id == "checks.forensics.passivity")
    assert pas_z.status == pas_h.status
    assert pas_z.measured == pytest.approx(pas_h.measured, rel=0.0, abs=1e-12)


def test_wilkinson_complete_populates_credibility_states_honestly() -> None:
    net = _wilkinson_3port(n_freqs=21)
    rep = diagnose_network(net, origin="em_simulation")
    assert "credibility_states" in rep.metadata
    cred = rep.metadata["credibility_states"]
    assert cred["execution_success"] is True
    assert cred["evidence_complete"] is True
    assert cred["spec_satisfied"] is None
    # X-Ray has no contract spec; signoff requires spec evaluation.
    assert cred["signoff_eligible"] is False


def test_cli_diagnose_strict_and_non_strict_exit_codes(tmp_path) -> None:
    # A 3-port passive Wilkinson with complex port Z0 triggers reciprocity OOS on partial mask;
    # here verify CLI diagnose handles clean vs strict warning/OOS honestly.
    net = _wilkinson_3port(n_freqs=21)
    p = tmp_path / "wilkinson.s3p"
    write_touchstone(net, p)

    runner = CliRunner()
    res = runner.invoke(app, ["diagnose", str(p), "--json"])
    assert res.exit_code in (0, 1)
    res_strict = runner.invoke(app, ["diagnose", str(p), "--strict", "--json"])
    if '"overall_status": "PASS"' in res.stdout:
        assert res_strict.exit_code == 0
    else:
        assert res_strict.exit_code != 0


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("placeholder", [0.0 + 0.0j, 999.0 + 123.0j])
def test_mcp_rf_audit_sparam_partial_mask_never_passes(
    tmp_path, strict: bool, placeholder: complex
) -> None:
    from rfauto_contract.integrations.mcp_server import rf_audit_sparam

    base = _wilkinson_3port(n_freqs=21)
    s_mod = base.s.copy()
    s_mod[:, 0, 1] = placeholder
    net = NetworkData(freq_hz=base.freq_hz, s=s_mod, z0=base.z0, name="wilkinson_mcp")
    p = tmp_path / f"wilkinson_mcp_{int(strict)}_{int(abs(placeholder))}.s3p"
    write_touchstone(net, p)

    mask_2d = [[True, False, True], [True, True, True], [True, True, True]]
    out = rf_audit_sparam(
        str(p),
        artifact_origin="em_simulation",
        measured_mask=mask_2d,
        strict=strict,
    )
    assert out["overall_status"] == "OUT_OF_SCOPE"
    assert out["exit_code"] == 1
    assert out["is_error"] is True
    cred = out["credibility_states"]
    assert cred["execution_success"] is True
    assert cred["evidence_complete"] is False
    assert cred["physics_verified"] is False
    assert cred["spec_satisfied"] is None
    assert cred["eligible_for_ranking"] is False
    assert cred["signoff_eligible"] is False
    assert any("partial" in r for r in cred["blocking_reasons"])


def test_mcp_rf_audit_sparam_complete_and_passive_false_filter(tmp_path) -> None:
    from rfauto_contract.integrations.mcp_server import rf_audit_sparam

    net = _wilkinson_3port(n_freqs=21)
    p = tmp_path / "wilkinson_full.s3p"
    write_touchstone(net, p)

    full = rf_audit_sparam(str(p), artifact_origin="em_simulation")
    assert full["overall_status"] == "PASS"
    assert full["exit_code"] == 0
    assert full["is_error"] is False
    assert full["credibility_states"]["evidence_complete"] is True
    assert full["credibility_states"]["physics_verified"] is True
    assert full["credibility_states"]["signoff_eligible"] is False

    # When passive=False and reciprocal=False filter out passivity & reciprocity,
    # filtered partial-mask check must respect caller's flags.
    mask_2d = [[True, False, True], [True, True, True], [True, True, True]]
    unfiltered_off = rf_audit_sparam(
        str(p),
        artifact_origin="em_simulation",
        measured_mask=mask_2d,
        passive=False,
        reciprocal=False,
    )
    assert unfiltered_off["overall_status"] == "PASS"
    assert unfiltered_off["exit_code"] == 0
    assert unfiltered_off["is_error"] is False

