"""Regression tests for Server32C v6 audit fixes (RFContract).

100% synthetic fixtures covering:
1. ADS DSCRDATA / non-numeric MDIF blocks raise TouchstoneLoadError (CLI rc=3 JSON,
   batch-diagnose status=PARSE_ERROR, zero RUNTIME_ERROR).
2. Legacy HFSS .s2p with Re(z0) <= 0 yields honest TDR OUT_OF_SCOPE
   (reason_code=NON_POSITIVE_REAL_Z0) instead of crashing with ValueError.
3. batch-diagnose origin="auto" inspects comment header signatures (VNA vs EM)
   and emits explicit origin_inferred & origin_inference_reason fields.
4. Wheel-safe BOUND_PRESETS["nevanlinna_pick"] resolves from an arbitrary foreign CWD.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rfauto_contract.checks.time_domain import check_tdr_profile
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.engine.batch import _infer_origin_with_reason, batch_diagnose_dir
from rfauto_contract.integrations.cli import app
from rfauto_contract.io.mdif import parse_mdif_text
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.services.diagnosis import diagnose_file
from rfauto_contract.services.presets import BOUND_PRESETS

runner = CliRunner()


def _synthetic_zero_real_z0_s2p() -> str:
    head = [
        "! Exported from synthetic test fixture",
        "! Port[1] = 1:1",
        "! Port[2] = 2:1",
        "# GHZ S RI R 50",
    ]
    z0_lines = [
        "! Port Impedance-0 50 -0 50" if k < 2 else "! Port Impedance50 0 50 0"
        for k in range(20)
    ]
    rows = [f"{1.0 + k} 0.05 0.0 0.9 0.0 0.9 0.0 0.05 0.0" for k in range(20)]
    return "\n".join(head + z0_lines + rows) + "\n"


def test_mdif_dscrdata_raises_structured_load_error(tmp_path: Path) -> None:
    mdf_txt = """BEGIN DSCRDATA
% model x y
SYNTH_PARTNUM 1.0 2.0
END DSCRDATA
"""
    with pytest.raises(TouchstoneLoadError, match="DSCRDATA"):
        parse_mdif_text(mdf_txt)

    f = tmp_path / "synthetic_dataset.mdf"
    f.write_text(mdf_txt, encoding="utf-8")

    res = runner.invoke(app, ["diagnose", str(f), "--origin", "em_simulation", "--json"])
    assert res.exit_code == 3
    payload = json.loads(res.stdout)
    assert payload["exit_code"] == 3
    assert payload["error_code"] == "TOUCHSTONE_LOAD_ERROR"

    bd = batch_diagnose_dir(tmp_path, origin="auto", workers=1, use_cache=False)
    assert bd["runtime_errors"] == 0
    assert bd["parse_errors"] == 1
    assert bd["items"][0]["status"] == "PARSE_ERROR"


def test_mdif_non_numeric_row_raises_load_error() -> None:
    mdf_txt = """# GHz S RI R 50
BEGIN ACDATA
% F S11(complex)
NOT_A_FLOAT 0.1 0.0
END ACDATA
"""
    with pytest.raises(TouchstoneLoadError, match="non-numeric"):
        parse_mdif_text(mdf_txt)


def test_zero_real_z0_tdr_returns_oos_not_crash(tmp_path: Path) -> None:
    f = tmp_path / "synthetic_zero_real_z0.s2p"
    f.write_text(_synthetic_zero_real_z0_s2p(), encoding="utf-8")

    rep = diagnose_file(f, origin="em_simulation", cache=None)
    by_id = {r.rule_id: r for r in rep.results}
    assert "checks.tdr" in by_id
    tdr_res = by_id["checks.tdr"]
    assert tdr_res.status == CheckStatus.OUT_OF_SCOPE
    assert tdr_res.details.get("reason_code") == "NON_POSITIVE_REAL_Z0"
    assert tdr_res.details.get("nonpositive_ports") == [1, 2]

    # Direct check_tdr_profile call must also abstain cleanly
    net = load_touchstone(f)
    direct = check_tdr_profile(net, port=1)
    assert direct.status == CheckStatus.OUT_OF_SCOPE
    assert direct.details.get("reason_code") == "NON_POSITIVE_REAL_Z0"

    bd = batch_diagnose_dir(tmp_path, origin="em_simulation", workers=1, use_cache=False)
    assert bd["runtime_errors"] == 0
    assert bd["items"][0]["tdr"] == "OUT_OF_SCOPE"


def test_batch_origin_header_inference(tmp_path: Path) -> None:
    s_vna = tmp_path / "sweep_01.s2p"
    s_vna.write_text(
        "! Rohde & Schwarz ZVA24 measurement export\n"
        "# GHz S RI R 50\n"
        "1.0 0.01 0.0 0.99 0.0 0.99 0.0 0.01 0.0\n",
        encoding="utf-8",
    )
    s_em = tmp_path / "vna_named_but_hfss_header.s2p"
    s_em.write_text(
        "! Exported by ANSYS HFSS 2025 R1\n"
        "# GHz S RI R 50\n"
        "1.0 0.01 0.0 0.99 0.0 0.99 0.0 0.01 0.0\n",
        encoding="utf-8",
    )
    s_def = tmp_path / "plain_01.s2p"
    s_def.write_text(
        "# GHz S RI R 50\n"
        "1.0 0.01 0.0 0.99 0.0 0.99 0.0 0.01 0.0\n",
        encoding="utf-8",
    )

    assert _infer_origin_with_reason(s_vna) == ("vna_measurement", "header_vna_signature")
    assert _infer_origin_with_reason(s_em) == ("em_simulation", "header_em_signature")
    assert _infer_origin_with_reason(s_def) == ("em_simulation", "default_em_simulation")

    bd = batch_diagnose_dir(tmp_path, origin="auto", workers=1, use_cache=False)
    by_name = {it["file"]: it for it in bd["items"]}
    assert by_name["sweep_01.s2p"]["origin"] == "vna_measurement"
    assert by_name["sweep_01.s2p"]["origin_inferred"] is True
    assert by_name["sweep_01.s2p"]["origin_inference_reason"] == "header_vna_signature"
    assert by_name["vna_named_but_hfss_header.s2p"]["origin"] == "em_simulation"
    assert by_name["vna_named_but_hfss_header.s2p"]["origin_inference_reason"] == (
        "header_em_signature"
    )


def test_nevanlinna_preset_resolves_from_foreign_cwd(tmp_path: Path) -> None:
    _, params = BOUND_PRESETS["nevanlinna_pick"]
    sample_path = Path(params["load_sparam"])
    old_cwd = Path.cwd()
    try:
        os.chdir(tmp_path)
        assert sample_path.is_file(), f"Preset sample missing from foreign CWD: {sample_path}"
    finally:
        os.chdir(old_cwd)
