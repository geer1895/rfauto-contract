"""C-110CT-SYMPY40: 40/40 SymPy <-> production live cross-checks and negative controls."""

from __future__ import annotations

import math

import pytest

sp = pytest.importorskip("sympy")

from sympy_bounds_audit import (  # noqa: E402
    BOUNDS_AUDIT_CATALOG,
    _live_impl_checks,
    run_b1_b40_sympy_audit,
)

from rfauto_contract.bounds import analytical_bounds  # noqa: E402


def test_sympy_audit_full_40_of_40_live_and_symbolic() -> None:
    audit = run_b1_b40_sympy_audit()
    assert audit["total"] == 40
    assert audit["symbolic_checked_count"] == 40
    assert audit["live_impl_checked_count"] == 40
    assert audit["verified"] == 40
    assert audit["failed"] == []
    for entry in audit["entries"]:
        assert entry["live_impl_checked"] is True, entry["b_code"]
        assert entry["live_impl_detail"] and "raised" not in entry["live_impl_detail"]
    ids = {e["sympy_proof_id"] for e in BOUNDS_AUDIT_CATALOG}
    assert "sym_b30_coax_te11_bessel_root" in ids
    assert "sym_b39_evm_gaussian_pn" in ids


def test_live_checks_catch_small_angle_evm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: the B39 live check must reject the small-angle EVM approximation."""

    def small_angle(snr_db: float, *, rms_phase_noise_deg: float = 0.0) -> float:
        sig = math.radians(abs(rms_phase_noise_deg))
        return 100.0 * math.sqrt(10.0 ** (-snr_db / 10.0) + sig**2)

    monkeypatch.setattr(analytical_bounds, "compute_evm_floor_pct", small_angle)
    ok, _detail = _live_impl_checks(sp, codes=("B39",))["B39"]
    assert ok is False


def test_live_checks_catch_rounded_db_constants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative controls: rounded 4.343 (B7) and 27.3 (B15) constants must be detected."""
    from rfauto_contract.bounds.packs import passive

    monkeypatch.setattr(analytical_bounds, "_DB_PER_NEPER", 4.343)
    monkeypatch.setattr(passive, "_DB_PER_NEPER", 4.343)
    monkeypatch.setattr(analytical_bounds, "_ALPHA_D_DB_COEFF", 27.3)
    monkeypatch.setattr(passive, "_ALPHA_D_DB_COEFF", 27.3)
    res = _live_impl_checks(sp, codes=("B7", "B15"))
    assert res["B7"][0] is False
    assert res["B15"][0] is False


def test_dielectric_loss_uses_exact_coefficient() -> None:
    coeff = 20.0 * math.pi / math.log(10.0)
    assert coeff == pytest.approx(27.287527, abs=1e-6)
    lam0 = 299_792_458.0 / 10e9
    got = analytical_bounds.compute_dielectric_loss_db_per_m(10e9, 3.5, 0.02)
    assert got == pytest.approx(coeff * math.sqrt(3.5) * 0.02 / lam0, rel=1e-14)
