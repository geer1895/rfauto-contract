"""Unit tests for YAML contract loading, anchor-relative path resolution, and Touchstone I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rfauto_contract.core.models import NetworkData
from rfauto_contract.io import (
    ContractLoadError,
    TouchstoneLoadError,
    load_contract,
    load_contract_from_text,
    load_touchstone,
    resolve_glob_paths,
    resolve_relative_path,
    write_touchstone,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples"


def test_load_all_example_contracts_anchored_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    yaml_files = sorted(EXAMPLES_DIR.glob("*/rf-contract.yaml"))
    assert len(yaml_files) >= 4

    for yaml_path in yaml_files:
        loaded = load_contract(yaml_path)
        assert loaded.source_path == yaml_path.resolve()
        assert loaded.base_dir == yaml_path.parent.resolve()
        nominal = loaded.resolve_nominal_path()
        assert nominal is not None
        assert nominal.is_relative_to(REPO_ROOT.resolve())
        assert not nominal.is_relative_to(tmp_path)

    lna = load_contract(EXAMPLES_DIR / "active_lna_small_signal" / "rf-contract.yaml")
    tx_path = lna.resolve_path(lna.spec.bounds["active_two_port"]["transistor_sparam"])
    assert tx_path == (
        EXAMPLES_DIR / "active_lna_small_signal" / "data" / "transistor_bias_point.s2p"
    ).resolve()

    flt = load_contract(EXAMPLES_DIR / "passive_filter_3p5ghz" / "rf-contract.yaml")
    sec = flt.resolve_secondary_path()
    assert sec == (
        EXAMPLES_DIR / "passive_filter_3p5ghz" / "data" / "secondary_openems.s2p"
    ).resolve()
    assert len(flt.resolve_corner_paths()) == 4


def test_resolve_glob_and_absolute_paths(tmp_path: Path) -> None:
    corner_dir = tmp_path / "corners"
    corner_dir.mkdir()
    b_file = corner_dir / "b.s2p"
    a_file = corner_dir / "a.s2p"
    a_file.write_text("", encoding="utf-8")
    b_file.write_text("", encoding="utf-8")

    # Explicit duplicate + glob should sort and deduplicate.
    resolved = resolve_glob_paths(["./corners/*.s2p", "./corners/a.s2p"], tmp_path)
    assert resolved == [a_file.resolve(), b_file.resolve()]

    abs_target = b_file.resolve()
    assert resolve_relative_path(abs_target, tmp_path / "other") == abs_target


def test_contract_load_errors(tmp_path: Path) -> None:
    with pytest.raises(ContractLoadError, match="not found"):
        load_contract(tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad_syntax.yaml"
    bad_yaml.write_text("schema_version: '0.1'\nname: [unclosed", encoding="utf-8")
    with pytest.raises(ContractLoadError, match="Invalid YAML"):
        load_contract(bad_yaml)

    list_root = tmp_path / "list_root.yaml"
    list_root.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ContractLoadError, match="YAML mapping"):
        load_contract(list_root)

    invalid_schema = tmp_path / "invalid.yaml"
    invalid_schema.write_text("schema_version: '0.1'\nname: 'Oops'\n", encoding="utf-8")
    with pytest.raises(ContractLoadError, match="validation failed"):
        load_contract(invalid_schema)

    loaded_mem = load_contract_from_text(
        """
schema_version: "0.1"
name: "In-Memory"
device:
  passive: true
  reciprocal: true
  num_ports: 1
artifacts:
  nominal: "./dut.s1p"
""",
        base_dir=tmp_path,
    )
    assert loaded_mem.resolve_nominal_path() == (tmp_path / "dut.s1p").resolve()


@pytest.mark.parametrize("n_ports", [1, 2, 3])
@pytest.mark.parametrize("freq_unit", ["Hz", "MHz", "GHz"])
@pytest.mark.parametrize("fmt", ["ri", "ma", "db"])
def test_touchstone_roundtrip_formats_and_ports(
    tmp_path: Path, n_ports: int, freq_unit: str, fmt: str
) -> None:
    rng = np.random.default_rng(42 + n_ports)
    freq_hz = np.linspace(1.0e9, 3.0e9, 11)
    # Generate strictly passive symmetric S-parameter samples.
    raw = (rng.normal(size=(11, n_ports, n_ports)) + 1j * rng.normal(size=(11, n_ports, n_ports)))
    s = 0.2 * (raw + np.swapaxes(raw, 1, 2)) / 2.0
    z0_val = 37.0 if n_ports == 1 else (75.0 if n_ports == 3 else 50.0)
    z0 = np.full(n_ports, z0_val, dtype=np.complex128)

    net = NetworkData(freq_hz=freq_hz, s=s, z0=z0, name=f"test_{n_ports}p")
    out_path = tmp_path / f"sample_{freq_unit}_{fmt}.s{n_ports}p"
    written = write_touchstone(net, out_path, freq_unit=freq_unit, fmt=fmt)
    assert written == out_path.resolve()
    assert written.exists()

    loaded = load_touchstone(written)
    assert loaded.n_ports == n_ports
    assert loaded.n_freqs == 11
    assert loaded.source_path == out_path.resolve()
    np.testing.assert_allclose(loaded.freq_hz, freq_hz, rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(loaded.s, s, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(loaded.z0, z0, rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError):
        loaded.s[0, 0, 0] = 999.0


def test_touchstone_load_errors(tmp_path: Path) -> None:
    with pytest.raises(TouchstoneLoadError, match="not found"):
        load_touchstone(tmp_path / "does_not_exist.s2p")

    corrupt = tmp_path / "corrupt.s2p"
    corrupt.write_text("not a valid touchstone file\n???\n", encoding="utf-8")
    with pytest.raises(TouchstoneLoadError, match="Failed to parse|Invalid Touchstone"):
        load_touchstone(corrupt)
