"""Counterexample-first tests for origin='auto' and batch origin manifests.

Covers:
1. Public infer_origin_with_reason export and backward-compatible private aliases.
2. Single-file diagnose_file(..., origin="auto") and CLI diagnose --origin auto
   (keeping CLI default as "em_simulation" and strict threshold parity).
3. batch_diagnose_dir / batch-diagnose origin_counts, origin_inference_reason_counts,
   JSON & CSV --origin-manifest overrides, and strict cache-key isolation.
4. Loud rc=3 failure on malformed manifests or invalid origin values.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rfauto_contract.engine.batch import (
    _infer_origin,
    _infer_origin_with_reason,
    batch_diagnose_dir,
)
from rfauto_contract.engine.cache import ResultCache
from rfauto_contract.integrations.cli import app
from rfauto_contract.services.diagnosis import diagnose_file

runner = CliRunner()


def _write_s2p(path: Path, *, header: str = "", s21: float = 0.99, s11: float = 0.01) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    if header:
        lines.append(header)
    lines.append("# GHz S RI R 50")
    for k in range(12):
        f_ghz = 1.0 + 0.1 * k
        lines.append(f"{f_ghz:.3f} {s11:.6f} 0.0 {s21:.6f} 0.0 {s21:.6f} 0.0 {s11:.6f} 0.0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_public_infer_origin_with_reason_and_aliases(tmp_path: Path) -> None:
    from rfauto_contract.engine.batch import infer_origin_with_reason

    assert _infer_origin_with_reason is infer_origin_with_reason

    vna = _write_s2p(tmp_path / "sweep_01.s2p", header="! Rohde & Schwarz ZNB20")
    em_override = _write_s2p(tmp_path / "vna_named.s2p", header="! ANSYS HFSS 2025 R1")
    fn_vna = _write_s2p(tmp_path / "dut_measured_01.s2p")
    default_em = _write_s2p(tmp_path / "filter_01.s2p")

    assert infer_origin_with_reason(vna) == ("vna_measurement", "header_vna_signature")
    assert infer_origin_with_reason(em_override) == ("em_simulation", "header_em_signature")
    assert infer_origin_with_reason(fn_vna) == ("vna_measurement", "filename_keyword")
    assert infer_origin_with_reason(default_em) == ("em_simulation", "default_em_simulation")
    assert _infer_origin(vna) == "vna_measurement"
    assert _infer_origin(default_em) == "em_simulation"


def test_diagnose_file_origin_auto_and_cache_isolation(tmp_path: Path) -> None:
    # sigma_max = 1.003: fails em_simulation (tol=5e-4), passes vna_measurement (tol=8e-3).
    vna_file = _write_s2p(
        tmp_path / "sweep_slight_excess.s2p",
        header="! Keysight PNA N5227B measurement",
        s21=1.003,
        s11=0.0,
    )
    cache = ResultCache(tmp_path / ".rfauto_contract_cache")

    rep_auto = diagnose_file(vna_file, origin="auto", cache=cache)
    rep_exp = diagnose_file(vna_file, origin="vna_measurement", cache=None)
    rep_em = diagnose_file(vna_file, origin="em_simulation", cache=cache)

    assert rep_auto.metadata["origin"] == "vna_measurement"
    assert rep_auto.metadata["artifact_origin"] == "vna_measurement"
    assert rep_auto.metadata["origin_inferred"] is True
    assert rep_auto.metadata["origin_inference_reason"] == "header_vna_signature"

    # Threshold parity with explicit origin.
    by_auto = {r.rule_id: r for r in rep_auto.results}
    by_exp = {r.rule_id: r for r in rep_exp.results}
    by_em = {r.rule_id: r for r in rep_em.results}
    assert (
        by_auto["checks.forensics.passivity"].status
        == by_exp["checks.forensics.passivity"].status
    )
    assert by_auto["checks.forensics.passivity"].status.value == "PASS"
    assert by_em["checks.forensics.passivity"].status.value == "FAIL"
    assert by_auto["checks.forensics.passivity"].limit == by_exp["checks.forensics.passivity"].limit
    assert rep_auto.exit_code == rep_exp.exit_code

    # Cache isolation: explicit vna_measurement must not reuse auto's origin_inferred=True.
    rep_exp_cached = diagnose_file(vna_file, origin="vna_measurement", cache=cache)
    assert rep_exp_cached.metadata.get("origin_inferred") is not True
    rep_auto_cached = diagnose_file(vna_file, origin="auto", cache=cache)
    assert rep_auto_cached.metadata["origin"] == "vna_measurement"
    assert rep_auto_cached.metadata["origin_inferred"] is True
    assert rep_auto_cached.metadata["origin_inference_reason"] == "header_vna_signature"


def test_cli_diagnose_default_em_and_origin_auto(tmp_path: Path) -> None:
    vna_file = _write_s2p(
        tmp_path / "meas_slight_excess.s2p",
        header="! Rohde & Schwarz ZVA40",
        s21=1.003,
        s11=0.0,
    )

    # Default CLI origin MUST remain em_simulation (backward compatibility).
    res_def = runner.invoke(app, ["diagnose", str(vna_file), "--json"])
    payload_def = json.loads(res_def.stdout)
    assert res_def.exit_code == payload_def["exit_code"] == 1
    assert payload_def["metadata"]["artifact_origin"] == "em_simulation"
    assert "origin_inferred" not in payload_def["metadata"]

    # Explicit --origin auto infers vna_measurement and records metadata.
    res_auto = runner.invoke(app, ["diagnose", str(vna_file), "--origin", "auto", "--json"])
    payload_auto = json.loads(res_auto.stdout)
    assert res_auto.exit_code == payload_auto["exit_code"] == 0
    assert payload_auto["metadata"]["origin"] == "vna_measurement"
    assert payload_auto["metadata"]["artifact_origin"] == "vna_measurement"
    assert payload_auto["metadata"]["origin_inferred"] is True
    assert payload_auto["metadata"]["origin_inference_reason"] == "header_vna_signature"

    # Invalid origin fails loudly with rc=3 and matching JSON exit_code.
    res_bad = runner.invoke(app, ["diagnose", str(vna_file), "--origin", "bogus", "--json"])
    payload_bad = json.loads(res_bad.stdout)
    assert res_bad.exit_code == payload_bad["exit_code"] == 3


def test_batch_diagnose_origin_counts_and_manifest_json_csv(tmp_path: Path) -> None:
    net_dir = tmp_path / "corpus"
    _write_s2p(net_dir / "sub" / "sweep_01.s2p")
    _write_s2p(net_dir / "plain_02.s2p", header="! Rohde & Schwarz ZNB8")
    _write_s2p(net_dir / "sub" / "auto_vna.s2p", header="! Keysight ENA E5071C")
    _write_s2p(net_dir / "plain_em.s2p")

    json_manifest = tmp_path / "origins.json"
    json_manifest.write_text(
        json.dumps(
            {
                "sub/sweep_01.s2p": "vna_measurement",
                "plain_02.s2p": "em_simulation",
            }
        ),
        encoding="utf-8",
    )

    csv_header = tmp_path / "origins_hdr.csv"
    csv_header.write_text(
        "file,origin\nsub/sweep_01.s2p,vna_measurement\nplain_02.s2p,em_simulation\n",
        encoding="utf-8",
    )

    csv_no_header = tmp_path / "origins_nohdr.csv"
    csv_no_header.write_text(
        "./sub\\sweep_01.s2p,vna_measurement\nplain_02.s2p,em_simulation\n",
        encoding="utf-8",
    )

    for mf in (json_manifest, csv_header, csv_no_header):
        bd = batch_diagnose_dir(
            net_dir,
            origin="auto",
            workers=1,
            use_cache=False,
            origin_manifest=mf,
        )
        assert bd["origin_counts"] == {"em_simulation": 2, "vna_measurement": 2}
        assert bd["origin_inference_reason_counts"] == {
            "default_em_simulation": 1,
            "header_vna_signature": 1,
            "manifest": 2,
        }
        by_file = {it["file"]: it for it in bd["items"]}
        assert by_file["sub/sweep_01.s2p"]["origin"] == "vna_measurement"
        assert by_file["sub/sweep_01.s2p"]["origin_inferred"] is False
        assert by_file["sub/sweep_01.s2p"]["origin_inference_reason"] == "manifest"
        assert by_file["plain_02.s2p"]["origin"] == "em_simulation"
        assert by_file["plain_02.s2p"]["origin_inferred"] is False
        assert by_file["plain_02.s2p"]["origin_inference_reason"] == "manifest"
        assert by_file["sub/auto_vna.s2p"]["origin"] == "vna_measurement"
        assert by_file["sub/auto_vna.s2p"]["origin_inferred"] is True
        assert by_file["sub/auto_vna.s2p"]["origin_inference_reason"] == "header_vna_signature"
        assert by_file["plain_em.s2p"]["origin"] == "em_simulation"
        assert by_file["plain_em.s2p"]["origin_inferred"] is True
        assert by_file["plain_em.s2p"]["origin_inference_reason"] == "default_em_simulation"

    out_json = tmp_path / "batch_out.json"
    res = runner.invoke(
        app,
        [
            "batch-diagnose",
            str(net_dir),
            "--origin",
            "auto",
            "--origin-manifest",
            str(json_manifest),
            "--workers",
            "1",
            "--no-cache",
            "--out",
            str(out_json),
        ],
    )
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert res.exit_code == payload["exit_code"] == 0
    assert payload["origin_counts"] == {"em_simulation": 2, "vna_measurement": 2}
    assert payload["origin_inference_reason_counts"] == {
        "default_em_simulation": 1,
        "header_vna_signature": 1,
        "manifest": 2,
    }


def test_batch_diagnose_manifest_cache_isolation(tmp_path: Path) -> None:
    net_dir = tmp_path / "corpus"
    _write_s2p(
        net_dir / "dut.s2p",
        header="! Rohde & Schwarz ZVA24",
        s21=1.003,
        s11=0.0,
    )
    cache_dir = tmp_path / ".rfauto_contract_cache"

    # 1. Auto infers vna_measurement -> PASS
    r_auto1 = batch_diagnose_dir(
        net_dir, origin="auto", workers=1, use_cache=True, cache_dir=cache_dir
    )
    assert r_auto1["items"][0]["origin"] == "vna_measurement"
    assert r_auto1["items"][0]["origin_inferred"] is True
    assert r_auto1["items"][0]["origin_inference_reason"] == "header_vna_signature"
    assert r_auto1["items"][0]["passivity"] == "PASS"

    # 2. Manifest forces same vna_measurement -> MUST NOT reuse auto cache entry
    mf_vna = tmp_path / "mf_vna.json"
    mf_vna.write_text(json.dumps({"dut.s2p": "vna_measurement"}), encoding="utf-8")
    r_mf_vna = batch_diagnose_dir(
        net_dir,
        origin="auto",
        workers=1,
        use_cache=True,
        cache_dir=cache_dir,
        origin_manifest=mf_vna,
    )
    assert r_mf_vna["items"][0]["origin"] == "vna_measurement"
    assert r_mf_vna["items"][0]["origin_inferred"] is False
    assert r_mf_vna["items"][0]["origin_inference_reason"] == "manifest"
    assert r_mf_vna["items"][0]["passivity"] == "PASS"

    # 3. Manifest forces em_simulation -> MUST FAIL passivity (tol=5e-4)
    mf_em = tmp_path / "mf_em.json"
    mf_em.write_text(json.dumps({"dut.s2p": "em_simulation"}), encoding="utf-8")
    r_mf_em = batch_diagnose_dir(
        net_dir,
        origin="auto",
        workers=1,
        use_cache=True,
        cache_dir=cache_dir,
        origin_manifest=mf_em,
    )
    assert r_mf_em["items"][0]["origin"] == "em_simulation"
    assert r_mf_em["items"][0]["origin_inferred"] is False
    assert r_mf_em["items"][0]["origin_inference_reason"] == "manifest"
    assert r_mf_em["items"][0]["passivity"] == "FAIL"


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("bad_origin.json", json.dumps({"a.s2p": "auto"})),
        ("bad_origin2.json", json.dumps({"a.s2p": "measured"})),
        ("list.json", json.dumps(["a.s2p", "vna_measurement"])),
        ("broken.json", "{not valid json"),
        ("bad_col.csv", "a.s2p,vna_measurement,extra\n"),
        ("one_col.csv", "a.s2p\n"),
        ("bad_val.csv", "file,origin\na.s2p,bogus\n"),
        ("conflict.csv", "./a.s2p,em_simulation\na.s2p,vna_measurement\n"),
    ],
)
def test_batch_diagnose_malformed_manifest_fails_loudly_rc3(
    tmp_path: Path, name: str, content: str
) -> None:
    net_dir = tmp_path / "corpus"
    _write_s2p(net_dir / "a.s2p")
    mf = tmp_path / name
    mf.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError):
        batch_diagnose_dir(net_dir, origin="auto", workers=1, use_cache=False, origin_manifest=mf)

    res = runner.invoke(
        app,
        [
            "batch-diagnose",
            str(net_dir),
            "--origin-manifest",
            str(mf),
            "--no-cache",
        ],
    )
    assert res.exit_code == 3


def test_batch_diagnose_missing_manifest_fails_loudly_rc3(tmp_path: Path) -> None:
    net_dir = tmp_path / "corpus"
    _write_s2p(net_dir / "a.s2p")
    missing = tmp_path / "does_not_exist.json"

    with pytest.raises(FileNotFoundError):
        batch_diagnose_dir(
            net_dir, origin="auto", workers=1, use_cache=False, origin_manifest=missing
        )

    res = runner.invoke(
        app,
        [
            "batch-diagnose",
            str(net_dir),
            "--origin-manifest",
            str(missing),
            "--no-cache",
        ],
    )
    assert res.exit_code == 3
