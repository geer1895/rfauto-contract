"""Wave W8 tests: Touchstone 2.0/2.1, CITIFILE, MDIF, Redheffer ripple & spurious planning."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.core.models import NetworkData
from rfauto_contract.integrations.cli import app
from rfauto_contract.io import (
    MdifDataset,
    build_mixed_mode_transform,
    load_citifile,
    load_mdif,
    load_touchstone_v21,
    parse_touchstone_v21_text,
)
from rfauto_contract.io.touchstone import TouchstoneLoadError
from rfauto_contract.services.budget import (
    evaluate_broadband_mismatch_budget,
    redheffer_star_2port,
)
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.services.spurious_plan import (
    SpuriousPlanSpec,
    evaluate_spurious_plan,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
_WIN_DRIVE_RE = re.compile(r"[A-Za-z]:\\")


def _fmt_complex_rows(mat: np.ndarray) -> str:
    return " ".join(f"{val.real:.12g} {val.imag:.12g}" for val in mat)


def test_w8_touchstone_v21_orders_formats_reference_and_noise(tmp_path: Path) -> None:
    # 2-port [Two-Port Data Order] 21_12 vs 12_21 must agree exactly.
    s11, s12, s21, s22 = 0.1 + 0.05j, 0.2 - 0.1j, 0.7 + 0.25j, -0.15 + 0.02j
    txt_21_12 = f"""! Touchstone 2.1 21_12 test
[Version] 2.1
# GHz S RI R 50
[Number of Ports] 2
[Two-Port Data Order] 21_12
[Number of Frequencies] 1
[Reference] 75 50
[Network Data]
3.5 {s11.real} {s11.imag} {s21.real} {s21.imag} {s12.real} {s12.imag} {s22.real} {s22.imag}
[Noise Data]
3.5 1.25 0.35 45.0 0.2
[End]
"""
    txt_12_21 = txt_21_12.replace("21_12", "12_21").replace(
        f"{s21.real} {s21.imag} {s12.real} {s12.imag}",
        f"{s12.real} {s12.imag} {s21.real} {s21.imag}",
    )
    p21 = tmp_path / "dut_21_12.s2p"
    p21.write_text(txt_21_12, encoding="utf-8")
    n21 = load_touchstone_v21(p21)
    n12 = parse_touchstone_v21_text(txt_12_21)
    assert np.allclose(n21.s, n12.s, atol=1e-14)
    assert np.allclose(n21.s[0, 1, 0], s21, atol=1e-14)
    assert np.allclose(n21.s[0, 0, 1], s12, atol=1e-14)
    assert np.allclose(n21.z0, np.array([75.0, 50.0]))
    assert n21.noise is not None
    assert np.isclose(n21.noise.nfmin_db[0], 1.25)
    assert np.isclose(n21.noise.rn_ohm[0], 0.2 * 75.0)

    # Symmetric 3-port Lower vs Upper must reconstruct identical full matrices.
    sym = np.array(
        [
            [0.1 + 0.01j, 0.4 - 0.1j, 0.2 + 0.05j],
            [0.4 - 0.1j, -0.05 + 0.02j, 0.5 + 0.1j],
            [0.2 + 0.05j, 0.5 + 0.1j, 0.08 - 0.03j],
        ],
        dtype=np.complex128,
    )
    lower_vals = [sym[r, c] for r in range(3) for c in range(r + 1)]
    upper_vals = [sym[r, c] for r in range(3) for c in range(r, 3)]
    hdr = "[Version] 2.0\n# GHz S RI R 50\n[Number of Ports] 3\n[Number of Frequencies] 1\n"
    n_lo = parse_touchstone_v21_text(
        hdr
        + "[Matrix Format] Lower\n[Network Data]\n2.0 "
        + _fmt_complex_rows(np.array(lower_vals))
    )
    n_hi = parse_touchstone_v21_text(
        hdr
        + "[Matrix Format] Upper\n[Network Data]\n2.0 "
        + _fmt_complex_rows(np.array(upper_vals))
    )
    assert np.allclose(n_lo.s[0], sym, atol=1e-12)
    assert np.allclose(n_hi.s[0], sym, atol=1e-12)

    # Missing required headers raise TouchstoneLoadError.
    with pytest.raises(TouchstoneLoadError):
        parse_touchstone_v21_text("# GHz S RI R 50\n[Number of Ports] 2\n[Network Data]\n1 0 0")
    with pytest.raises(TouchstoneLoadError):
        parse_touchstone_v21_text("[Version] 2.1\n[Number of Ports] 2\n[End]")


def test_w8_touchstone_v21_mixed_mode_unitary_parity() -> None:
    rng = np.random.default_rng(42)
    mm_tokens = ["D1,2", "D3,4", "C1,2", "C3,4"]
    m_mat = build_mixed_mode_transform(mm_tokens, 4)
    ortho_err = float(np.linalg.norm(m_mat.conj().T @ m_mat - np.eye(4), ord="fro"))
    assert ortho_err <= 1e-14

    # Random passive-like 4-port single-ended matrix -> S_mm = M @ S_se @ M^H
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    s_se_ref = a / (np.linalg.norm(a, ord=2) + 0.25)
    s_mm = m_mat @ s_se_ref @ m_mat.conj().T

    flat_mm = " ".join(
        f"{s_mm[r, c].real:.16g} {s_mm[r, c].imag:.16g}" for r in range(4) for c in range(4)
    )
    ts_txt = (
        "[Version] 2.1\n"
        "# GHz S RI R 50\n"
        "[Number of Ports] 4\n"
        "[Number of Frequencies] 1\n"
        "[Mixed-Mode Order] D1,2 D3,4 C1,2 C3,4\n"
        "[Network Data]\n"
        f"10.0 {flat_mm}\n"
        "[End]\n"
    )
    net_se = parse_touchstone_v21_text(ts_txt, convert_mixed_mode_to_se=True)
    max_err = float(np.max(np.abs(net_se.s[0] - s_se_ref)))
    assert max_err <= 1e-13

    net_mm = parse_touchstone_v21_text(ts_txt, convert_mixed_mode_to_se=False)
    assert float(np.max(np.abs(net_mm.s[0] - s_mm))) <= 1e-13


def test_w8_citifile_and_mdif_parsers(tmp_path: Path) -> None:
    # CITIFILE A.01.01 mixing RI, MAGANGLE, and DBANGLE.
    s11 = 0.08 + 0.02j
    s21 = 0.85 * complex(math.cos(math.radians(-30.0)), math.sin(math.radians(-30.0)))
    s12_db = -20.0
    s12_ang = 15.0
    s12 = (10.0 ** (s12_db / 20.0)) * complex(
        math.cos(math.radians(s12_ang)), math.sin(math.radians(s12_ang))
    )
    s22 = -0.05 + 0.01j
    cti_txt = f"""CITIFILE A.01.01
NAME DEMO_FILTER
VAR FREQ MAG 2
DATA S[1,1] RI
DATA S[2,1] MAGANGLE
DATA S[1,2] DBANGLE
DATA S[2,2] RI
VAR_LIST_BEGIN
2.0e9
4.0e9
VAR_LIST_END
BEGIN
{s11.real},{s11.imag}
{s11.real},{s11.imag}
END
BEGIN
0.85,-30.0
0.85,-30.0
END
BEGIN
{s12_db},{s12_ang}
{s12_db},{s12_ang}
END
BEGIN
{s22.real},{s22.imag}
{s22.real},{s22.imag}
END
"""
    cti_path = tmp_path / "demo.cti"
    cti_path.write_text(cti_txt, encoding="utf-8")
    net_cti = load_citifile(cti_path)
    assert net_cti.n_ports == 2
    assert net_cti.name == "DEMO_FILTER"
    assert np.allclose(net_cti.s[0, 0, 0], s11, atol=1e-12)
    assert np.allclose(net_cti.s[0, 1, 0], s21, atol=1e-12)
    assert np.allclose(net_cti.s[0, 0, 1], s12, atol=1e-12)
    assert np.allclose(net_cti.s[0, 1, 1], s22, atol=1e-12)
    diag = diagnose_network(net_cti, origin="vna_measurement")
    assert diag.results

    # Generalized MDIF multi-VAR sweep.
    mdf_txt = """! Multi-temperature sweep
# GHz S RI R 50
VAR TempC(real) = -40.0
VAR Corner(string) = "cold"
BEGIN S_DATA_COLD
% freq(real) S[1,1](complex) S[2,1](complex) S[1,2](complex) S[2,2](complex)
2.0 0.05 0.01 0.88 -0.10 0.88 -0.10 0.05 0.01
3.0 0.06 0.02 0.86 -0.12 0.86 -0.12 0.06 0.02
END
VAR TempC(real) = 85.0
VAR Corner(string) = "hot"
BEGIN S_DATA_HOT
% freq(real) S[1,1](complex) S[2,1](complex) S[1,2](complex) S[2,2](complex)
2.0 0.09 0.02 0.80 -0.15 0.80 -0.15 0.09 0.02
3.0 0.11 0.03 0.77 -0.18 0.77 -0.18 0.11 0.03
END
"""
    mdf_path = tmp_path / "sweep.mdf"
    mdf_path.write_text(mdf_txt, encoding="utf-8")
    ds = load_mdif(mdf_path)
    assert isinstance(ds, MdifDataset)
    assert len(ds.blocks) == 2
    assert ds.var_names == ["TempC", "Corner"]
    assert ds.blocks[0].params == {"TempC": -40.0, "Corner": "cold"}
    assert ds.blocks[1].params == {"TempC": 85.0, "Corner": "hot"}
    assert np.isclose(ds.blocks[0].network.freq_hz[0], 2.0e9)
    assert np.isclose(abs(ds.blocks[0].network.s[0, 1, 0]), abs(0.88 - 0.10j))
    assert np.isclose(abs(ds.blocks[1].network.s[1, 1, 0]), abs(0.77 - 0.18j))


def test_w8_redheffer_star_and_broadband_mismatch_ripple() -> None:
    # Singularity-free identity at S21=0 (open/isolator).
    s_open = np.zeros((3, 2, 2), dtype=np.complex128)
    s_open[:, 0, 0] = 0.2
    s_open[:, 1, 1] = 0.3
    s_line = np.zeros((3, 2, 2), dtype=np.complex128)
    s_line[:, 1, 0] = s_line[:, 0, 1] = 0.9
    cas = redheffer_star_2port(s_open, s_line)
    assert np.all(np.isfinite(cas))
    assert np.allclose(cas[:, 1, 0], 0.0)
    assert np.allclose(cas[:, 0, 0], 0.2)

    # Standing-wave mismatch ripple between two reflective passive stages separated by delay line.
    freqs = np.linspace(2.0e9, 4.0e9, 201)
    tau = 2.0e-9
    ph = np.exp(-1j * 2.0 * math.pi * freqs * tau)
    s_a = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_a[:, 0, 0] = 0.1
    s_a[:, 1, 1] = 0.35
    s_a[:, 1, 0] = s_a[:, 0, 1] = 0.60
    s_line = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_line[:, 1, 0] = s_line[:, 0, 1] = 0.98 * ph
    s_b = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_b[:, 0, 0] = 0.35
    s_b[:, 1, 1] = 0.1
    s_b[:, 1, 0] = s_b[:, 0, 1] = 0.60
    net_a = NetworkData(freq_hz=freqs, s=s_a, z0=np.array([50.0, 50.0]), name="stage_a")
    net_line = NetworkData(freq_hz=freqs, s=s_line, z0=np.array([50.0, 50.0]), name="line")
    net_b = NetworkData(freq_hz=freqs, s=s_b, z0=np.array([50.0, 50.0]), name="stage_b")

    res = evaluate_broadband_mismatch_budget([net_a, net_line, net_b])
    assert res["status"] == "PASS"
    assert res["exit_code"] == 0
    assert res["mismatch_ripple_pp_db"] > 1.0
    assert res["worst_vswr_in"] > 1.0
    json.dumps(res, allow_nan=False)

    # Non-passive stage marked passive=True MUST trigger HARD_VIOLATION (exit_code == 2).
    s_bad = np.zeros((freqs.size, 2, 2), dtype=np.complex128)
    s_bad[:, 1, 0] = s_bad[:, 0, 1] = 1.25
    net_bad = NetworkData(freq_hz=freqs, s=s_bad, z0=np.array([50.0, 50.0]), name="bad_passive")
    res_bad = evaluate_broadband_mismatch_budget([net_a, net_bad])
    assert res_bad["status"] == "HARD_VIOLATION"
    assert res_bad["exit_code"] == 2
    assert res_bad["violating_stage"] == "bad_passive"


def test_w8_spurious_plan_and_cli() -> None:
    spec = SpuriousPlanSpec(
        f_rf_min_hz=2.4e9,
        f_rf_max_hz=2.5e9,
        f_if_min_hz=0.4e9,
        f_if_max_hz=0.45e9,
        injection="auto",
        max_m=5,
        max_n=5,
        target_sfdr_dbc=55.0,
    )
    res = evaluate_spurious_plan(spec)
    assert res["derived"] is True
    assert res["recommended_injection"] in ("high_side", "low_side")
    assert set(res["plans"].keys()) == {"high_side", "low_side"}
    assert "filter_advice" in res["plans"]["high_side"]
    # Verify no (1,1,-) fundamental leaked into spur hits.
    for plan in res["plans"].values():
        assert all(not (h["m"] == 1 and h["n"] == 1 and h["sign"] == "-") for h in plan["hits"])
    json.dumps(res, allow_nan=False)

    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "spurious",
            "--f-rf-min-ghz",
            "2.4",
            "--f-rf-max-ghz",
            "2.5",
            "--f-if-min-ghz",
            "0.4",
            "--f-if-max-ghz",
            "0.45",
            "--injection",
            "auto",
            "--json",
        ],
    )
    assert cli_res.exit_code in (0, 1)
    payload = json.loads(cli_res.stdout)
    assert payload["recommended_injection"] == res["recommended_injection"]


def test_w8_version_skill_mirrors_and_no_windows_paths() -> None:
    assert __version__ == "3.0.0rc1"
    s1 = (REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert s1 == s2

    for rel in (
        "src/rfauto_contract/io/touchstone21.py",
        "src/rfauto_contract/io/citifile.py",
        "src/rfauto_contract/io/mdif.py",
        "src/rfauto_contract/services/spurious_plan.py",
        "tests/unit/test_w8_formats_ripple_spurious.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert _WIN_DRIVE_RE.search(txt) is None, f"Windows drive path leaked in {rel}"
