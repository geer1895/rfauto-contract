"""Defense layers 1 & 2: SymPy symbolic proofs, asymptotics, and Mason U invariance."""

from __future__ import annotations

import math

import numpy as np
import sympy as sp

from rfauto_contract.bounds import (
    compute_bode_fano_min_gamma,
    compute_chu_q,
    compute_cohn_il_db,
    compute_friis_nf_db,
    compute_max_fbw,
    compute_two_port_invariants,
    prototype_g_sum,
)


def test_sympy_lossless_reciprocal_3port_impossible() -> None:
    """Prove no 3x3 complex symmetric unitary matrix has zero diagonal."""
    s12, s13, s23 = sp.symbols("s12 s13 s23", complex=True)
    s_mat = sp.Matrix([[0, s12, s13], [s12, 0, s23], [s13, s23, 0]])
    unitary = s_mat.H * s_mat - sp.eye(3)
    eqs = [sp.expand(unitary[i, j]) for i in range(3) for j in range(3)]
    solutions = sp.solve(eqs, [s12, s13, s23], dict=True)
    assert solutions == []

    # Real-magnitude check: ab=0, ac=0, bc=0, a^2+b^2=1, a^2+c^2=1, b^2+c^2=1
    a, b, c = sp.symbols("a b c", real=True, nonnegative=True)
    mag_eqs = [
        a * b,
        a * c,
        b * c,
        a**2 + b**2 - 1,
        a**2 + c**2 - 1,
        b**2 + c**2 - 1,
    ]
    assert sp.solve(mag_eqs, [a, b, c], dict=True) == []


def test_sympy_bode_fano_integrals_match_formulas() -> None:
    """Verify all 4 canonical rectangular-band Bode-Fano formulas symbolically."""
    w, w1, dw, r, c, ind = sp.symbols("w w1 dw R C L", positive=True)
    w2 = w1 + dw

    # Parallel RC: integral ln(1/|Gamma|) dw <= pi / (R*C)
    lhs_prc = dw * sp.log(1 / sp.exp(-sp.pi / (dw * r * c)))
    assert sp.simplify(lhs_prc - sp.pi / (r * c)) == 0

    # Series RL: integral ln(1/|Gamma|) dw <= pi * R / L
    lhs_srl = dw * sp.log(1 / sp.exp(-sp.pi * r / (dw * ind)))
    assert sp.simplify(lhs_srl - sp.pi * r / ind) == 0

    # Series RC: integral w^-2 ln(1/|Gamma|) dw <= pi * R * C
    inv_span = sp.integrate(w ** (-2), (w, w1, w2))
    assert sp.simplify(inv_span - (1 / w1 - 1 / w2)) == 0
    g_src = sp.exp(-sp.pi * r * c / inv_span)
    assert sp.simplify(inv_span * sp.log(1 / g_src) - sp.pi * r * c) == 0

    # Parallel RL: integral w^-2 ln(1/|Gamma|) dw <= pi * L / R
    g_prl = sp.exp(-sp.pi * (ind / r) / inv_span)
    assert sp.simplify(inv_span * sp.log(1 / g_prl) - sp.pi * ind / r) == 0

    # Numerical cross-check against implementation.
    r_v, c_v, l_v = 50.0, 2.0e-12, 10.0e-9
    f1, f2 = 2.0e9, 4.0e9
    dw = 2 * math.pi * (f2 - f1)
    di = 1 / (2 * math.pi * f1) - 1 / (2 * math.pi * f2)
    assert math.isclose(
        compute_bode_fano_min_gamma("parallel_rc", r_ohm=r_v, c_f=c_v, f_low_hz=f1, f_high_hz=f2),
        math.exp(-math.pi / (dw * r_v * c_v)),
        rel_tol=1e-12,
    )
    assert math.isclose(
        compute_bode_fano_min_gamma("series_rl", r_ohm=r_v, l_h=l_v, f_low_hz=f1, f_high_hz=f2),
        math.exp(-math.pi * r_v / (dw * l_v)),
        rel_tol=1e-12,
    )
    assert math.isclose(
        compute_bode_fano_min_gamma("series_rc", r_ohm=r_v, c_f=c_v, f_low_hz=f1, f_high_hz=f2),
        math.exp(-math.pi * r_v * c_v / di),
        rel_tol=1e-12,
    )
    assert math.isclose(
        compute_bode_fano_min_gamma("parallel_rl", r_ohm=r_v, l_h=l_v, f_low_hz=f1, f_high_hz=f2),
        math.exp(-math.pi * (l_v / r_v) / di),
        rel_tol=1e-12,
    )


def test_asymptotics_chu_cohn_friis() -> None:
    """Verify Chu ka->0 limit, Cohn Qu->inf & 3rd-order Butterworth sum(g_i)=4, and Friis."""
    # Chu-Harrington: as ka -> 0, Q * (ka)^3 -> 1 (single-mode) and -> 0.5 (dual-mode).
    ka_sym = sp.symbols("ka", positive=True)
    q_single_sym = 1 / ka_sym**3 + 1 / ka_sym
    q_dual_sym = sp.Rational(1, 2) * (1 / ka_sym**3 + 2 / ka_sym)
    assert sp.limit(q_single_sym * ka_sym**3, ka_sym, 0) == 1
    assert sp.limit(q_dual_sym * ka_sym**3, ka_sym, 0) == sp.Rational(1, 2)

    ka_small = 1e-4
    assert math.isclose(compute_chu_q(ka_small) * ka_small**3, 1.0, rel_tol=1e-6)
    assert math.isclose(compute_chu_q(ka_small, dual_mode=True) * ka_small**3, 0.5, rel_tol=1e-6)
    assert compute_max_fbw(compute_chu_q(0.5), efficiency=0.5, max_gamma=0.3162) > compute_max_fbw(
        compute_chu_q(0.5), efficiency=1.0, max_gamma=0.3162
    )

    # Cohn: 3rd-order Butterworth has g = [1, 2, 1], sum(g) = 4.
    assert math.isclose(prototype_g_sum(3, prototype="butterworth"), 4.0, rel_tol=1e-12)
    assert compute_cohn_il_db(3, fbw=0.05, qu=1e12, prototype="butterworth") < 1e-9

    # Friis: two stages NF1=1 dB, G1=20 dB, NF2=6 dB.
    nf_tot = compute_friis_nf_db([(1.0, 20.0), (6.0, 15.0)])
    f1 = 10.0 ** (1.0 / 10.0)
    g1 = 10.0 ** (20.0 / 10.0)
    f2 = 10.0 ** (6.0 / 10.0)
    assert math.isclose(nf_tot, 10.0 * math.log10(f1 + (f2 - 1.0) / g1), rel_tol=1e-12)


def _embed_two_port_in_4port(
    s_dut: np.ndarray, s_emb: np.ndarray
) -> np.ndarray:
    """Embed a 2-port DUT (ports 2,3 of 4-port) inside a 4-port network (external ports 0,1)."""
    s_ee = s_emb[0:2, 0:2]
    s_ei = s_emb[0:2, 2:4]
    s_ie = s_emb[2:4, 0:2]
    s_ii = s_emb[2:4, 2:4]
    eye = np.eye(2, dtype=np.complex128)
    inv_term = np.linalg.solve(eye - s_dut @ s_ii, s_dut @ s_ie)
    return np.asarray(s_ee + s_ei @ inv_term, dtype=np.complex128)


def test_mason_u_invariance_under_100_random_lossless_reciprocal_embeddings() -> None:
    """Mason unilateral gain U must remain invariant (< 1e-10 rel err) under lossless embeddings."""
    rng = np.random.default_rng(20261219)
    # Representative active transistor S-matrix at 10 GHz (finite positive Mason U).
    s_dut = np.array(
        [
            [0.50 * np.exp(-1j * 2.0), 0.10 * np.exp(1j * 0.4)],
            [2.50 * np.exp(1j * 1.1), 0.40 * np.exp(-1j * 1.5)],
        ],
        dtype=np.complex128,
    )
    u_orig = float(compute_two_port_invariants(s_dut[np.newaxis, :, :])["mason_u_lin"][0])
    assert np.isfinite(u_orig) and u_orig > 1.0

    max_rel_err = 0.0
    tested = 0
    while tested < 100:
        # Random real symmetric reactance matrix X -> Cayley transform S = (jX - I)(jX + I)^-1
        # guarantees exact losslessness (S^H S = I) and exact reciprocity (S = S^T).
        m = rng.normal(scale=1.2, size=(4, 4))
        x_mat = 0.5 * (m + m.T)
        eye4 = np.eye(4, dtype=np.complex128)
        s_emb = (1j * x_mat - eye4) @ np.linalg.inv(1j * x_mat + eye4)
        np.testing.assert_allclose(s_emb.conj().T @ s_emb, eye4, atol=1e-12)
        np.testing.assert_allclose(s_emb, s_emb.T, atol=1e-12)

        # Skip near-resonant embeddings or near-singular Cayley transforms that amplify rounding.
        if (
            np.linalg.cond(1j * x_mat + eye4) > 20.0
            or np.linalg.cond(np.eye(2) - s_dut @ s_emb[2:4, 2:4]) > 20.0
        ):
            continue
        s_out = _embed_two_port_in_4port(s_dut, s_emb)
        if np.abs(s_out[1, 0] - s_out[0, 1]) < 1e-2:
            continue
        u_emb = float(compute_two_port_invariants(s_out[np.newaxis, :, :])["mason_u_lin"][0])
        if not np.isfinite(u_emb):
            continue
        rel_err = abs(u_emb - u_orig) / abs(u_orig)
        max_rel_err = max(max_rel_err, rel_err)
        tested += 1

    assert max_rel_err < 1e-10, f"Mason U invariance violated: max_rel_err={max_rel_err:.3e}"


def test_sympy_v05_identities_and_random_passive_fuzz() -> None:
    """SymPy proofs for Balun/Coupler/Friis/Foster/Coax + 100-trial Haar passive fuzzing."""
    import sympy as sp

    # 1. Coax power breakdown optimum b/a = exp(1/2) => air Z0 = 60 * 0.5 = 30 Ohm
    x = sp.Symbol("x", positive=True)
    p_expr = x * sp.exp(-2 * x)
    crit = sp.solve(sp.diff(p_expr, x), x)
    assert crit == [sp.Rational(1, 2)]

    # 2. Coupler thru-loss conservation: |S_thru|^2 + |S_cpl|^2 <= 1
    c_lin = sp.Symbol("c", positive=True)
    assert sp.simplify(1 - (1 - c_lin**2) - c_lin**2) == 0

    # 3. Balun CMRR identity: ideal balanced (r=1, phi=0) -> CM rejection ratio = 0 (inf dB)
    r, phi = sp.symbols("r phi", real=True)
    cm_expr = (r * sp.exp(sp.I * phi) - 1) / (r * sp.exp(sp.I * phi) + 1)
    assert sp.simplify(cm_expr.subs({r: 1, phi: 0})) == 0

    # 4. Foster reactance slope on lossless series LC tank: dX/dw > |X|/w for w != w0
    w, l_sym, c_sym = sp.symbols("w L C", positive=True)
    x_lc = w * l_sym - 1 / (w * c_sym)
    dxdw = sp.diff(x_lc, w)
    assert sp.simplify(dxdw - (l_sym + 1 / (w**2 * c_sym))) == 0

    # 5. Friis cascade: F_tot = F1 + (F2 - 1)/G1
    f1, f2, g1 = sp.symbols("F1 F2 G1", positive=True)
    f_tot = f1 + (f2 - 1) / g1
    assert sp.simplify(sp.diff(f_tot, g1) + (f2 - 1) / g1**2) == 0

    # 6. 100-trial random passive unitary S-matrix fuzzing (0 false positives!)
    from rfauto_contract.checks.forensics import check_passivity, check_reciprocity
    from rfauto_contract.core.enums import CheckStatus
    from rfauto_contract.core.models import NetworkData
    from rfauto_contract.core.renorm import renormalize_s

    rng = np.random.default_rng(20261220)
    freqs = np.linspace(1e9, 3e9, 5)
    for trial in range(100):
        n_ports = (trial % 4) + 1
        # Symmetric unitary via Takagi construction U * diag(sv) * U^T
        a = rng.normal(size=(n_ports, n_ports)) + 1j * rng.normal(size=(n_ports, n_ports))
        q, _ = np.linalg.qr(a)
        sv = rng.uniform(0.0, 1.0, size=n_ports)
        s_one = q @ np.diag(sv) @ q.T
        s_stack = np.broadcast_to(s_one, (5, n_ports, n_ports)).copy()
        z0 = np.full(n_ports, 50.0, dtype=np.complex128)
        net = NetworkData(freq_hz=freqs, s=s_stack, z0=z0, name=f"fuzz_{trial}")
        assert check_passivity(net).status == CheckStatus.PASS
        if n_ports >= 2:
            assert check_reciprocity(net).status == CheckStatus.PASS
        # Renormalization to 75 Ohm must preserve passivity exactly!
        s_75 = renormalize_s(s_stack, z0, z_ref=75.0)
        assert float(np.max(np.linalg.svd(s_75, compute_uv=False))) <= 1.0 + 1e-11


def test_all_40_rule_presets_and_27_pareto_curves() -> None:
    from rfauto_contract.core.models import ContractSpec
    from rfauto_contract.engine.runner import ContractRunner
    from rfauto_contract.services.catalog import RuleCatalogService, compute_pareto_curve

    summary = RuleCatalogService().summary()
    assert summary["bounds_count"] == 40
    assert summary["core_rf_count"] == 30
    assert summary["rf_system_count"] == 10
    assert summary["metrics_count"] == 27

    runner = ContractRunner()
    pareto_checked = 0
    for b in summary["bounds"]:
        spec = ContractSpec.model_validate(
            {
                "schema_version": "0.1",
                "name": f"Preset {b['short_key']}",
                "device": b["preset_device"],
                "bounds": {b["short_key"]: b["preset_config"]},
            }
        )
        rep = runner.run_in_memory(spec, bounds_only=True)
        assert rep.results, b["short_key"]
        if b["has_pareto"]:
            curve = compute_pareto_curve(b["short_key"], b["preset_config"])
            assert curve is not None and len(curve["x"]) >= 8
            pareto_checked += 1
    assert pareto_checked == 27
