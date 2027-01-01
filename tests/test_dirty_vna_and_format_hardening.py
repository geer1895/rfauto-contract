"""Regression tests for dirty VNA/Touchstone/MDIF/CITI formats and CLI exit-code parity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.io.touchstone_fast import _normalize_dirty_numeric_line


def test_normalize_dirty_numeric_line_fortran_d_and_tight_minus() -> None:
    assert _normalize_dirty_numeric_line("1.0D+0 -2.5d-1-3.0D-2 1.0d0") == (
        "1.0E+0 -2.5E-1 -3.0E-2 1.0E0"
    )
    assert _normalize_dirty_numeric_line("1.0 -20.0-10.0 -0.5-.25") == (
        "1.0 -20.0 -10.0 -0.5 -.25"
    )
    # Must preserve ordinary scientific notation and NaN/Inf tokens untouched.
    assert _normalize_dirty_numeric_line("2.4e-9 NaN -Inf") == "2.4e-9 NaN -Inf"


def test_fortran_d_exponent_and_tight_minus_parse(tmp_path: Path) -> None:
    s2p_d = tmp_path / "fortran_d.s2p"
    s2p_d.write_text(
        "! Legacy Fortran D exponent export\n"
        "# GHZ S RI R 50\n"
        "1.0D+0  1.0D-2  0.0D+0  9.5D-1  0.0D+0  9.5D-1  0.0D+0  1.0D-2  0.0D+0\n"
        "2.0d+0  2.0d-2 -1.0d-3  9.4d-1  1.0d-2  9.4d-1  1.0d-2  2.0d-2 -1.0d-3\n",
        encoding="utf-8",
    )
    net_d = load_touchstone(s2p_d)
    assert net_d.n_ports == 2
    assert np.allclose(net_d.freq_hz, [1.0e9, 2.0e9])
    assert net_d.s[0, 1, 0] == pytest.approx(0.95 + 0.0j, abs=1e-12)
    assert net_d.s[1, 0, 0] == pytest.approx(0.02 - 0.001j, abs=1e-12)

    s2p_tight = tmp_path / "tight_minus.s2p"
    s2p_tight.write_text(
        "! Tight minus sign without space delimiter\n"
        "# GHZ S DB R 50\n"
        "1.0 -20.0-10.0 -0.5-45.0 -0.5-45.0 -20.0-10.0\n"
        "2.0 -18.0-15.0 -0.6-50.0 -0.6-50.0 -18.0-15.0\n",
        encoding="utf-8",
    )
    net_t = load_touchstone(s2p_tight)
    assert net_t.n_ports == 2
    assert net_t.s.shape == (2, 2, 2)
    assert abs(net_t.s[0, 0, 0]) == pytest.approx(10.0 ** (-20.0 / 20.0), rel=1e-9)
    assert abs(net_t.s[0, 1, 0]) == pytest.approx(10.0 ** (-0.5 / 20.0), rel=1e-9)


def test_gbk_utf16_utf8_bom_and_ts2_mixed_mode(tmp_path: Path) -> None:
    payload = (
        "! 中文注释：测试 GBK/UTF-16/UTF-8 BOM\n"
        "# GHZ S RI R 50\n"
        "1.0 0.01 0.0 0.99 0.0 0.99 0.0 0.01 0.0\n"
        "2.0 0.02 0.0 0.98 0.0 0.98 0.0 0.02 0.0\n"
    )
    p_gbk = tmp_path / "gbk.s2p"
    p_gbk.write_bytes(payload.encode("gb18030"))
    p_u16 = tmp_path / "u16.s2p"
    p_u16.write_bytes(b"\xff\xfe" + payload.encode("utf-16-le"))
    p_u8 = tmp_path / "u8bom.s2p"
    p_u8.write_bytes(b"\xef\xbb\xbf" + payload.replace("\n", "\r\n").encode("utf-8"))

    for path in (p_gbk, p_u16, p_u8):
        net = load_touchstone(path)
        assert net.n_ports == 2
        assert net.s.shape == (2, 2, 2)
        assert np.allclose(net.freq_hz, [1.0e9, 2.0e9])

    ts2 = tmp_path / "ts2_fortran_tight.ts"
    ts2.write_bytes(
        (
            "[Version] 2.0\n"
            "! 中文参考阻抗\n"
            "# GHZ S RI R 50\n"
            "[Number of Ports] 2\n"
            "[Two-Port Data Order] 21_12\n"
            "[Number of Frequencies] 2\n"
            "[Reference] 50 75\n"
            "[Network Data]\n"
            "1.0D+0 1.0D-2-2.0D-3 9.0D-1 0.0D+0 9.0D-1 0.0D+0 1.0D-2-2.0D-3\n"
            "2.0D+0 2.0D-2-3.0D-3 8.8D-1 0.0D+0 8.8D-1 0.0D+0 2.0D-2-3.0D-3\n"
            "[End]\n"
        ).encode("gb18030")
    )
    net_ts2 = load_touchstone(ts2)
    assert np.allclose(net_ts2.z0.real, [50.0, 75.0])
    assert net_ts2.s[0, 0, 0] == pytest.approx(0.01 - 0.002j, abs=1e-12)


def test_corrupt_mdif_and_citi_fail_loud(tmp_path: Path) -> None:
    empty_mdf = tmp_path / "empty.mdf"
    empty_mdf.write_text("BEGIN ACDATA\n% F(real) S11(complex)\nEND\n", encoding="utf-8")
    with pytest.raises(TouchstoneLoadError):
        load_touchstone(empty_mdf)

    bad_mdf = tmp_path / "malformed.mdf"
    bad_mdf.write_text("not a valid mdif file\n", encoding="utf-8")
    with pytest.raises(TouchstoneLoadError):
        load_touchstone(bad_mdf)

    bad_cti = tmp_path / "missing_var.cti"
    bad_cti.write_text("CITIFILE A.01.00\nDATA S[1,1] RI\n", encoding="utf-8")
    with pytest.raises(TouchstoneLoadError):
        load_touchstone(bad_cti)


def test_cli_process_rc_matches_json_exit_code(tmp_path: Path) -> None:
    s2p = tmp_path / "thru_clean.s2p"
    s2p.write_text(
        "# GHZ S RI R 50\n"
        "1.0 0.01 0.0 0.99 0.0 0.99 0.0 0.01 0.0\n"
        "2.0 0.01 0.0 0.98 -0.05 0.98 -0.05 0.01 0.0\n"
        "3.0 0.01 0.0 0.97 -0.10 0.97 -0.10 0.01 0.0\n",
        encoding="utf-8",
    )
    bad = tmp_path / "nan_val.s2p"
    bad.write_text(
        "# GHZ S RI R 50\n"
        "1.0 NaN 0.0 0.99 0.0 0.99 0.0 0.01 0.0\n"
        "2.0 0.01 0.0 0.98 0.0 0.98 0.0 0.01 0.0\n",
        encoding="utf-8",
    )
    cli = Path(sys.executable).with_name("rfauto-contract.exe")
    if not cli.exists():
        cli = Path(sys.executable).with_name("rfauto-contract")
    cases = [
        [str(cli), "diagnose", str(s2p), "--origin", "vna_measurement", "--strict", "--json"],
        [str(cli), "diagnose", str(bad), "--origin", "vna_measurement", "--strict", "--json"],
        [str(cli), "stability", str(s2p), "--json"],
    ]
    for cmd in cases:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        data = json.loads(proc.stdout)
        assert data["exit_code"] == proc.returncode, (cmd, proc.returncode, data.get("exit_code"))
