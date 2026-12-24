"""ENH-04: multi-port VNA mixed-mode (4/8/12-port) & NoiseData hardening regressions."""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract.bounds.noise_circles import (
    NoiseCirclesMatchRule,
    compute_noise_factor_at_gamma,
    source_gamma_in_noise_frame,
)
from rfauto_contract.checks.forensics import (
    check_integrity,
    check_passivity,
    check_reciprocity,
)
from rfauto_contract.checks.mask_assertions import compute_mixed_mode_s, evaluate_spec_rule
from rfauto_contract.checks.si_pi_channel import _mixed_mode_at_50
from rfauto_contract.core.enums import CheckStatus, ComparisonOp
from rfauto_contract.core.models import (
    ContractSpec,
    DeviceCapabilities,
    NetworkData,
    NoiseData,
    SpecRuleConfig,
)
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.io.touchstone import TouchstoneLoadError, _sniff_needs_v21, load_touchstone
from rfauto_contract.io.touchstone21 import (
    TouchstoneConsistencyWarning,
    parse_touchstone_v21_text,
)
from rfauto_contract.io.touchstone_fast import parse_touchstone_fast
from rfauto_contract.reporters.charts import extract_interactive_chart_data
from rfauto_contract.services.diagnosis import diagnose_network

_RNG = np.random.default_rng(20261224)


def _rand_s(n_freqs: int, n_ports: int, scale: float = 0.3) -> np.ndarray:
    s = scale * (
        _RNG.standard_normal((n_freqs, n_ports, n_ports))
        + 1j * _RNG.standard_normal((n_freqs, n_ports, n_ports))
    )
    return np.asarray(s, dtype=np.complex128)


def _explicit_mixed_mode(s: np.ndarray, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Reference: full N-port M (diff rows, common rows) applied as M S M^-1."""
    n_ports = s.shape[1]
    k = len(pairs)
    m = np.zeros((2 * k, n_ports))
    for i, (p, n) in enumerate(pairs):
        m[i, p - 1], m[i, n - 1] = 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)
        m[k + i, p - 1], m[k + i, n - 1] = 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)
    used = [p - 1 for pair in pairs for p in pair]
    m_sq = m[:, used]
    s_sub = s[:, used, :][:, :, used]
    return np.asarray(m_sq[None] @ s_sub @ np.linalg.inv(m_sq)[None])


# --------------------------------------------------------------------------- mixed-mode


@pytest.mark.parametrize(
    ("n_ports", "pairs"),
    [
        (4, [(1, 2), (3, 4)]),
        (4, [(1, 3), (2, 4)]),
        (8, [(1, 2), (3, 4), (5, 6), (7, 8)]),
        (8, [(2, 1), (8, 5), (3, 7), (4, 6)]),
        (12, [(2 * i + 1, 2 * i + 2) for i in range(6)]),
        (12, [(1, 7), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12)]),
    ],
)
def test_mixed_mode_n_pair_matches_explicit_msm_inverse(
    n_ports: int, pairs: list[tuple[int, int]]
) -> None:
    s = _rand_s(5, n_ports)
    got = compute_mixed_mode_s(s, pairs)
    ref = _explicit_mixed_mode(s, pairs)
    assert got.shape == (5, 2 * len(pairs), 2 * len(pairs))
    assert np.max(np.abs(got - ref)) < 1e-12


def test_mixed_mode_4port_backward_compatible_with_legacy_matrix() -> None:
    s = _rand_s(7, 4)
    pairs = [(1, 2), (3, 4)]
    r = 1.0 / math.sqrt(2.0)
    m_legacy = r * np.array(
        [[1, -1, 0, 0], [0, 0, 1, -1], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.complex128
    )
    assert np.max(np.abs(compute_mixed_mode_s(s, pairs) - m_legacy @ s @ m_legacy.T)) < 1e-14


def test_device_capabilities_accepts_8_and_12_port_pairs_and_rejects_duplicates() -> None:
    DeviceCapabilities(
        passive=True, reciprocal=True, num_ports=8,
        differential_pairs=[(1, 2), (3, 4), (5, 6), (7, 8)],
    )
    DeviceCapabilities(
        passive=True, reciprocal=True, num_ports=12,
        differential_pairs=[(2 * i + 1, 2 * i + 2) for i in range(6)],
    )
    with pytest.raises(ValueError):
        DeviceCapabilities(
            passive=True, reciprocal=True, num_ports=8,
            differential_pairs=[(1, 2), (2, 3)],
        )
    with pytest.raises(ValueError):
        DeviceCapabilities(
            passive=True, reciprocal=True, num_ports=4,
            differential_pairs=[(1, 2), (3, 5)],
        )


def test_mixed_mode_metric_8port_sdd43_and_scd_offsets() -> None:
    freqs = np.linspace(1e9, 3e9, 5)
    s = _rand_s(freqs.size, 8, scale=0.1)
    pairs = [(1, 2), (3, 4), (5, 6), (7, 8)]
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(8, 50.0 + 0j))
    ref = _explicit_mixed_mode(s, pairs)
    for metric, po, pi, ro, ci in (
        ("sdd_db", 4, 3, 3, 2),
        ("scd_db", 2, 1, 4 + 1, 0),
        ("sdc_db", 1, 4, 0, 4 + 3),
        ("scc_db", 3, 3, 4 + 2, 4 + 2),
    ):
        rule = SpecRuleConfig(
            id=f"r_{metric}", metric=metric, port_out=po, port_in=pi,
            band=("1 GHz", "3 GHz"), op=ComparisonOp.LE, limit="100 dB",
        )
        res = evaluate_spec_rule(net, rule, differential_pairs=pairs)
        assert res.status == CheckStatus.PASS, res.message
        expect = float(np.max(20.0 * np.log10(np.abs(ref[:, ro, ci]))))
        assert res.measured == pytest.approx(expect, abs=1e-9)
    bad = SpecRuleConfig(
        id="bad", metric="sdd_db", port_out=5, port_in=1,
        band=("1 GHz", "3 GHz"), op=ComparisonOp.LE, limit="0 dB",
    )
    assert evaluate_spec_rule(net, bad, differential_pairs=pairs).status == CheckStatus.ERROR


def test_contract_spec_8port_mixed_mode_validates() -> None:
    spec = ContractSpec.model_validate(
        {
            "name": "8p",
            "device": {
                "passive": True, "reciprocal": True, "num_ports": 8,
                "differential_pairs": [[1, 2], [3, 4], [5, 6], [7, 8]],
            },
            "specs": [
                {"id": "sdd43", "metric": "sdd_db", "port_out": 4, "port_in": 3,
                 "band": ["1 GHz", "2 GHz"], "op": "<=", "limit": "0 dB"},
            ],
        }
    )
    assert spec.device.differential_pairs is not None
    assert len(spec.device.differential_pairs) == 4


def test_si_pi_mixed_mode_renormalizes_to_50_ohm_first() -> None:
    freqs = np.linspace(1e9, 4e9, 6)
    s = _rand_s(freqs.size, 4, scale=0.15)
    s = 0.5 * (s + np.swapaxes(s, 1, 2))
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(4, 75.0 + 0j))
    pairs = [(1, 2), (3, 4)]
    got = _mixed_mode_at_50(net, pairs)
    ref = compute_mixed_mode_s(renormalize_network(net, 50.0).s, pairs)
    assert np.max(np.abs(got - ref)) < 1e-12
    assert np.max(np.abs(got - compute_mixed_mode_s(s, pairs))) > 1e-3


def test_chart_mixed_mode_scd21_is_common_out_over_diff_in() -> None:
    freqs = np.linspace(1e9, 2e9, 4)
    s = np.zeros((freqs.size, 4, 4), dtype=np.complex128)
    s[:, 2, 0] = s[:, 0, 2] = 0.8
    s[:, 3, 1] = s[:, 1, 3] = 0.4
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(4, 50.0 + 0j))
    mm = extract_interactive_chart_data(net)["mixed_mode"]
    # Scd21 = 0.5 * (S31 - S32 + S41 - S42) = 0.5 * (0.8 - 0.4) = 0.2
    assert mm["scd21_db"][0] == pytest.approx(20.0 * math.log10(0.2), abs=1e-3)
    assert mm["sdd21_db"][0] == pytest.approx(20.0 * math.log10(0.6), abs=1e-3)
    s8 = _rand_s(freqs.size, 8, scale=0.1)
    net8 = NetworkData(freq_hz=freqs, s=s8, z0=np.full(8, 50.0 + 0j))
    mm8 = extract_interactive_chart_data(net8)["mixed_mode"]
    assert mm8["n_pairs"] == 4


# --------------------------------------------------------------------------- noise


def _noise_2port(z0: float, *, freqs_s: np.ndarray, noise_f: np.ndarray) -> NetworkData:
    n = noise_f.size
    noise = NoiseData(
        freq_hz=noise_f,
        nfmin_db=np.linspace(0.6, 1.2, n),
        gamma_opt=np.linspace(0.2, 0.5, n) * np.exp(1j * np.linspace(0.3, 1.1, n)),
        rn_ohm=np.linspace(8.0, 15.0, n),
        z0_ohm=z0,
    )
    s = np.zeros((freqs_s.size, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s[:, 1, 1] = 0.2
    s[:, 1, 0] = 3.0
    s[:, 0, 1] = 0.05
    return NetworkData(freq_hz=freqs_s, s=s, z0=np.full(2, complex(z0)), noise=noise)


def _f_invariant(nfmin_db: float, gopt: complex, rn: float, z0: float, z_src: float) -> float:
    y_opt = (1.0 / z0) * (1.0 - gopt) / (1.0 + gopt)
    y_s = 1.0 / z_src
    return 10.0 ** (nfmin_db / 10.0) + rn / y_s.real * abs(y_s - y_opt) ** 2


def test_renormalize_network_preserves_noise_object() -> None:
    f = np.linspace(1e9, 3e9, 5)
    net = _noise_2port(75.0, freqs_s=f, noise_f=f)
    ren = renormalize_network(net, 50.0)
    assert ren is not net
    assert ren.noise is net.noise
    assert ren.noise is not None and ren.noise.z0_ohm == 75.0


def test_source_gamma_moebius_and_75_ohm_nf50_matches_frame_invariant_formula() -> None:
    assert source_gamma_in_noise_frame(50.0, 50.0) == 0.0
    assert source_gamma_in_noise_frame(50.0, 75.0) == pytest.approx(-0.2)
    nfmin, gopt, rn = 1.0, 0.3 * np.exp(0.7j), 12.0
    f_frame = compute_noise_factor_at_gamma(
        nfmin, complex(gopt), rn, source_gamma_in_noise_frame(50.0, 75.0), z0_ohm=75.0
    )
    assert f_frame == pytest.approx(_f_invariant(nfmin, complex(gopt), rn, 75.0, 50.0), rel=1e-12)
    # The legacy gamma_s = 0 shortcut evaluates a 75-Ohm source instead (must differ).
    f_75 = compute_noise_factor_at_gamma(nfmin, complex(gopt), rn, 0.0j, z0_ohm=75.0)
    assert abs(f_75 - f_frame) > 1e-3


def test_nf_50ohm_metric_on_75_ohm_network_uses_50_ohm_source() -> None:
    f = np.linspace(1e9, 3e9, 5)
    net = _noise_2port(75.0, freqs_s=f, noise_f=f)
    rule = SpecRuleConfig(
        id="nf50", metric="nf_50ohm_db", band=("1 GHz", "3 GHz"),
        op=ComparisonOp.LE, limit="20 dB",
    )
    res = evaluate_spec_rule(net, rule)
    assert res.status == CheckStatus.PASS, res.message
    assert res.details["renorm_applied"] is True
    nf = net.noise
    assert nf is not None
    expect = [
        10.0 * math.log10(
            _f_invariant(float(nf.nfmin_db[i]), complex(nf.gamma_opt[i]), float(nf.rn_ohm[i]),
                         75.0, 50.0)
        )
        for i in range(f.size)
    ]
    assert res.measured == pytest.approx(max(expect), abs=1e-9)
    rmin = SpecRuleConfig(
        id="nfmin", metric="nfmin_db", band=("1 GHz", "3 GHz"),
        op=ComparisonOp.LE, limit="2 dB",
    )
    assert evaluate_spec_rule(net, rmin).measured == pytest.approx(1.2, abs=1e-12)


def test_b13_rule_explicit_75_ohm_reports_true_50_ohm_nf() -> None:
    spec = ContractSpec.model_validate(
        {"name": "b13", "device": {"passive": False, "reciprocal": False, "num_ports": 2}}
    )
    cfg = {"target_nf_db": 3.0, "nfmin_db": 1.0, "gamma_opt": 0.3 + 0.2j,
           "rn_ohm": 12.0, "z0": 75.0}
    res = NoiseCirclesMatchRule().evaluate(spec, cfg, Path("."))
    expect = 10.0 * math.log10(_f_invariant(1.0, 0.3 + 0.2j, 12.0, 75.0, 50.0))
    assert res.details["nf_50ohm_db"] == pytest.approx(expect, abs=1e-12)


def test_noise_metric_refuses_flat_clamp_extrapolation() -> None:
    f_s = np.linspace(1e9, 4e9, 7)
    net = _noise_2port(50.0, freqs_s=f_s, noise_f=np.linspace(2e9, 3e9, 3))
    rule = SpecRuleConfig(
        id="nfmin", metric="nfmin_db", band=("1 GHz", "4 GHz"),
        op=ComparisonOp.LE, limit="5 dB",
    )
    res = evaluate_spec_rule(net, rule)
    assert res.status == CheckStatus.ERROR
    assert "extrapolation forbidden" in res.message
    inside = rule.model_copy(update={"band": ("2 GHz", "3 GHz")})
    assert evaluate_spec_rule(net, inside).status == CheckStatus.PASS


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        ({"nfmin_db": [0.5, float("nan"), 0.7]}, "nfmin_db contains NaN/Inf"),
        ({"freq_hz": [1e9, 3e9, 2e9]}, "not ascending"),
        ({"freq_hz": [1e9, 2e9, 2e9]}, "duplicate"),
        ({"nfmin_db": [0.5, -0.1, 0.7]}, "nfmin_db < 0 dB"),
        ({"gamma_opt": [0.2, 1.0 + 0.0j, 0.3]}, "|gamma_opt| >= 1"),
        ({"rn_ohm": [10.0, 0.0, 12.0]}, "rn_ohm <= 0"),
        ({"gamma_opt": [0.2, complex(float("inf"), 0.0), 0.3]}, "gamma_opt contains NaN/Inf"),
    ],
)
def test_corrupted_noise_block_detected_and_refused(
    mutate: dict[str, list[float]], needle: str
) -> None:
    base = {
        "freq_hz": [1e9, 2e9, 3e9],
        "nfmin_db": [0.5, 0.6, 0.7],
        "gamma_opt": [0.2, 0.25, 0.3],
        "rn_ohm": [10.0, 11.0, 12.0],
    }
    base.update(mutate)
    noise = NoiseData(**base)  # type: ignore[arg-type]
    issues = noise.integrity_issues()
    assert any(needle in i for i in issues), issues
    f = np.linspace(1e9, 3e9, 3)
    s = np.zeros((3, 2, 2), dtype=np.complex128)
    s[:, 1, 0] = s[:, 0, 1] = 0.5
    net = NetworkData(freq_hz=f, s=s, z0=np.full(2, 50.0 + 0j), noise=noise)
    rep = diagnose_network(net)
    ni = [r for r in rep.results if r.rule_id == "checks.forensics.noise_integrity"]
    assert len(ni) == 1 and ni[0].status == CheckStatus.FAIL
    assert rep.metadata["noise_integrity"]["clean"] is False
    rule = SpecRuleConfig(
        id="nf", metric="nf_50ohm_db", band=("1 GHz", "3 GHz"),
        op=ComparisonOp.LE, limit="9 dB",
    )
    assert evaluate_spec_rule(net, rule).status == CheckStatus.ERROR


def test_clean_noise_block_passes_integrity_in_diagnosis() -> None:
    f = np.linspace(1e9, 3e9, 5)
    rep = diagnose_network(_noise_2port(50.0, freqs_s=f, noise_f=f))
    ni = [r for r in rep.results if r.rule_id == "checks.forensics.noise_integrity"]
    assert ni and ni[0].status == CheckStatus.PASS
    assert rep.metadata["noise_integrity"] == {"clean": True, "issues": []}


def test_ts1_corrupted_noise_block_is_preserved_not_silently_dropped(tmp_path: Path) -> None:
    p = tmp_path / "lna.s2p"
    p.write_text(
        "# GHz S MA R 50\n"
        "1.0 0.2 0 3.0 0 0.05 0 0.2 0\n"
        "2.0 0.2 0 3.0 0 0.05 0 0.2 0\n"
        "1.0 0.8 0.3 30 0.2\n"
        "2.0 -0.5 0.3 40 0.2\n",
        encoding="utf-8",
    )
    net = load_touchstone(p)
    assert net.noise is not None
    assert any("nfmin_db < 0" in i for i in net.noise.integrity_issues())


def test_chart_noise_circles_nearest_neighbour_guard() -> None:
    f_s = np.linspace(1e9, 4e9, 7)
    net = _noise_2port(50.0, freqs_s=f_s, noise_f=np.linspace(2e9, 3e9, 3))
    circles = extract_interactive_chart_data(net)["noise_circles"]
    assert len(circles) == f_s.size
    assert circles[0] == []  # 1 GHz is 1 GHz away from the nearest noise point (2 GHz)
    assert circles[-1] == []
    assert len(circles[2]) == 3  # 2 GHz exact hit


# --------------------------------------------------------------------------- Touchstone 2.1

_TS21_NOISE_WRAPPED = (
    "[Version] 2.1\n"
    "# GHz S MA R 50\n"
    "[Number of Ports] 2\n"
    "[Two-Port Data Order] 12_21\n"
    "[Number of Frequencies] 2\n"
    "[Number of Noise Frequencies] 2\n"
    "[Network Data]\n"
    "1.0 0.2 0 0.05 0 3.0 0 0.2 0\n"
    "2.0 0.2 0 0.05 0 3.0 0 0.2 0\n"
    "[Noise Data]\n"
    "1.0 0.8 0.3\n"
    "   30 0.2\n"
    "2.0 0.9\n"
    "0.35 40 0.25\n"
    "[End]\n"
)


def test_ts21_multiline_wrapped_noise_data() -> None:
    net = parse_touchstone_v21_text(_TS21_NOISE_WRAPPED)
    assert net.noise is not None
    assert np.allclose(net.noise.freq_hz, [1e9, 2e9])
    assert np.allclose(net.noise.nfmin_db, [0.8, 0.9])
    assert np.allclose(np.abs(net.noise.gamma_opt), [0.3, 0.35])
    assert np.allclose(net.noise.rn_ohm, [10.0, 12.5])
    bad = _TS21_NOISE_WRAPPED.replace(
        "[Number of Noise Frequencies] 2", "[Number of Noise Frequencies] 3"
    )
    with pytest.raises(TouchstoneLoadError, match="Number of Noise Frequencies"):
        parse_touchstone_v21_text(bad)
    odd = _TS21_NOISE_WRAPPED.replace("0.35 40 0.25", "0.35 40")
    with pytest.raises(TouchstoneLoadError, match="multiple of 5"):
        parse_touchstone_v21_text(odd)


_MM_TS21 = (
    "[Version] 2.1\n"
    "# GHz S RI R 50\n"
    "[Number of Ports] 4\n"
    "[Number of Frequencies] 1\n"
    "[Reference] 100 100 25 25\n"
    "[Mixed-Mode Order] {order}\n"
    "{info}"
    "[Network Data]\n"
    "1.0 0.1 0 0.7 0 0.02 0 0 0 "
    "0.7 0 0.1 0 0 0 0.02 0 "
    "0.02 0 0 0 0.05 0 0.6 0 "
    "0 0 0.02 0 0.6 0 0.05 0\n"
    "[End]\n"
)


def test_ts21_hyphenated_mixed_mode_tokens_equal_comma_tokens() -> None:
    a = parse_touchstone_v21_text(_MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info=""))
    b = parse_touchstone_v21_text(_MM_TS21.format(order="D1-2 D3-4 C1-2 C3-4", info=""))
    assert np.max(np.abs(a.s - b.s)) == 0.0
    assert np.allclose(b.z0, 50.0)


def test_ts21_information_block_is_skipped() -> None:
    info = (
        "[Begin Information]\n"
        "[Number of Ports] 7\n"
        "[Reference] 1 2 3\n"
        "Some vendor free text 1.0 2.0\n"
        "[End Information]\n"
    )
    a = parse_touchstone_v21_text(_MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info=""))
    b = parse_touchstone_v21_text(_MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info=info))
    assert b.n_ports == 4
    assert np.max(np.abs(a.s - b.s)) == 0.0


def test_ts2_fast_parser_information_block_is_skipped(tmp_path: Path) -> None:
    p = tmp_path / "info.ts"
    p.write_text(
        "[Version] 2.0\n"
        "# GHz S RI R 50\n"
        "[Number of Ports] 2\n"
        "[Two-Port Data Order] 12_21\n"
        "[Number of Frequencies] 1\n"
        "[Begin Information]\n"
        "[Reference] 75 75\n"
        "[End Information]\n"
        "[Network Data]\n"
        "1.0 0.1 0 0.2 0 0.3 0 0.4 0\n"
        "[End]\n",
        encoding="utf-8",
    )
    net = parse_touchstone_fast(p)
    assert np.allclose(net.z0, 50.0)
    assert net.s[0, 0, 1] == pytest.approx(0.2) and net.s[0, 1, 0] == pytest.approx(0.3)


def test_ts21_reference_inconsistency_warns() -> None:
    # Not a mode-consistent per-row listing (pair 3,4: 50 != 4*25) -> spec per-port reading
    # [100, 50, 25, 25]; pair (1,2) has asymmetric SE refs -> Z_D != 4*Z_C warning.
    txt = _MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info="").replace(
        "[Reference] 100 100 25 25", "[Reference] 100 50 25 25"
    )
    with pytest.warns(TouchstoneConsistencyWarning, match="Z_D"):
        net = parse_touchstone_v21_text(txt)
    assert np.allclose(net.z0, [100.0, 50.0, 25.0, 25.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", TouchstoneConsistencyWarning)
        # Legacy per-mixed-mode-row listing (Z_D == 4 Z_C) -> SE 50 Ohm, no warning.
        legacy = parse_touchstone_v21_text(
            _MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info="")
        )
        assert np.allclose(legacy.z0, 50.0)
        # Spec per-port uniform references (or none, option-line R 50) -> SE 50 Ohm.
        uni = parse_touchstone_v21_text(
            _MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info="").replace(
                "[Reference] 100 100 25 25", "[Reference] 50 50 50 50"
            )
        )
        assert np.allclose(uni.z0, 50.0)
        none = parse_touchstone_v21_text(
            _MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info="").replace(
                "[Reference] 100 100 25 25\n", ""
            )
        )
        assert np.allclose(none.z0, 50.0)


def test_two_port_default_order_is_21_12_in_both_parsers(tmp_path: Path) -> None:
    body = (
        "[Version] 2.0\n"
        "# GHz S RI R 50\n"
        "[Number of Ports] 2\n"
        "[Number of Frequencies] 1\n"
        "[Network Data]\n"
        "1.0 0.1 0 0.2 0 0.3 0 0.4 0\n"
        "[End]\n"
    )
    p = tmp_path / "noorder.ts"
    p.write_text(body, encoding="utf-8")
    fast = parse_touchstone_fast(p)
    v21 = parse_touchstone_v21_text(body)
    assert np.max(np.abs(fast.s - v21.s)) == 0.0
    # 21_12 legacy order: second pair is S21, third is S12.
    assert v21.s[0, 1, 0] == pytest.approx(0.2) and v21.s[0, 0, 1] == pytest.approx(0.3)


def test_load_touchstone_sniffs_beyond_4kb_header(tmp_path: Path) -> None:
    header = "".join(f"! padding comment line {i:05d} {'x' * 60}\n" for i in range(120))
    assert len(header) > 4096 * 2
    p = tmp_path / "big_header.s4p"
    p.write_text(header + _MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info=""), encoding="utf-8")
    assert _sniff_needs_v21(p) is True
    net = load_touchstone(p)
    ref = parse_touchstone_v21_text(_MM_TS21.format(order="D1,2 D3,4 C1,2 C3,4", info=""))
    assert np.max(np.abs(net.s - ref.s)) < 1e-15
    assert np.allclose(net.z0, 50.0)
    ts1 = tmp_path / "plain.s1p"
    ts1.write_text("! freq at 2.1 GHz\n# GHz S MA R 50\n1.0 0.5 0\n2.1 0.5 0\n", encoding="utf-8")
    assert _sniff_needs_v21(ts1) is False


# --------------------------------------------------------------------------- measured_mask


def _reciprocal_passive_4port(z0: complex) -> NetworkData:
    freqs = np.linspace(1e9, 2e9, 4)
    s = _rand_s(freqs.size, 4, scale=0.12)
    s = 0.5 * (s + np.swapaxes(s, 1, 2))
    return NetworkData(freq_hz=freqs, s=s, z0=np.full(4, z0))


def test_partial_mask_zero_fill_would_contaminate_renormalization() -> None:
    net = _reciprocal_passive_4port(75.0 + 0j)
    mask = np.ones((4, 4), dtype=bool)
    mask[0, 2] = mask[2, 0] = False
    zf = NetworkData(
        freq_hz=net.freq_hz, s=np.where(mask[None], net.s, 0.0), z0=net.z0
    )
    true_ren = renormalize_network(net, 50.0).s
    zf_ren = renormalize_network(zf, 50.0).s
    # Measured entries change when unmeasured placeholders are zero-filled pre-renorm.
    assert np.max(np.abs((true_ren - zf_ren)[:, mask])) > 1e-4


def test_partial_mask_reciprocity_passivity_integrity_native_frame() -> None:
    net0 = _reciprocal_passive_4port(75.0 + 0j)
    mask = np.ones((4, 4), dtype=bool)
    mask[0, 2] = mask[2, 0] = False
    s_nan = net0.s.copy()
    s_nan[:, ~mask] = np.nan
    net = NetworkData(freq_hz=net0.freq_hz, s=s_nan, z0=net0.z0)

    r_int = check_integrity(net, measured_mask=mask)
    assert r_int.status == CheckStatus.PASS
    assert check_integrity(net).status == CheckStatus.FAIL

    r_rec = check_reciprocity(net, measured_mask=mask)
    assert r_rec.status == CheckStatus.PASS, r_rec.message
    assert r_rec.details["renorm_applied"] is False
    assert r_rec.details["measured_mask_applied"] is True
    assert (1, 3) not in [tuple(p) for p in r_rec.details["measured_pairs"]]

    r_pas = check_passivity(net, measured_mask=mask)
    assert r_pas.status == CheckStatus.PASS, r_pas.message
    assert r_pas.details["renorm_applied"] is False
    assert r_pas.details["passivity_bound"] == "measured_subcolumn_subrow_norm_lower_bound"

    rep = diagnose_network(net, measured_mask=mask)
    by_id = {r.rule_id: r for r in rep.results}
    assert by_id["checks.forensics.integrity"].status == CheckStatus.PASS
    assert by_id["checks.forensics.passivity"].status == CheckStatus.PASS
    assert by_id["checks.forensics.reciprocity"].status == CheckStatus.PASS


def test_partial_mask_passivity_lower_bound_detects_gain_on_measured_entries() -> None:
    freqs = np.linspace(1e9, 2e9, 3)
    s = np.zeros((3, 4, 4), dtype=np.complex128)
    s[:, 1, 0] = 0.9
    s[:, 2, 0] = 0.6  # measured column-1 energy 0.81 + 0.36 > 1
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 0] = mask[2, 0] = True
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(4, 50.0 + 0j))
    r = check_passivity(net, measured_mask=mask)
    assert r.status == CheckStatus.FAIL
    assert r.measured == pytest.approx(math.sqrt(0.81 + 0.36), rel=1e-12)


def test_partial_mask_complex_reference_reciprocity_abstains() -> None:
    net = _reciprocal_passive_4port(50.0 + 5.0j)
    mask = np.ones((4, 4), dtype=bool)
    mask[0, 3] = mask[3, 0] = False
    r = check_reciprocity(net, measured_mask=mask)
    assert r.status == CheckStatus.OUT_OF_SCOPE
    assert "complex port references" in r.message


def test_full_mask_and_50_ohm_behaviour_unchanged() -> None:
    net = _reciprocal_passive_4port(50.0 + 0j)
    full = np.ones((4, 4), dtype=bool)
    a = check_passivity(net)
    b = check_passivity(net, measured_mask=full)
    assert a.measured == b.measured and a.status == b.status
    r1 = check_reciprocity(net)
    r2 = check_reciprocity(net, measured_mask=full)
    assert r1.measured == pytest.approx(r2.measured)
    assert r2.details["renorm_applied"] is False  # already 50 Ohm: identity
