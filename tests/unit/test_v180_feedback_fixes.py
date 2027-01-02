"""Synthetic regression tests for rfauto-contract v1.8.0 feedback fixes."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from rfauto_contract import __version__
from rfauto_contract.checks.arbitration import arbitrate_solvers
from rfauto_contract.checks.cam_signoff import (
    CamSignoffManifest,
    evaluate_cam_signoff,
)
from rfauto_contract.checks.forensics import (
    _zero_fill_unmeasured,
    check_passivity,
    check_reciprocity,
)
from rfauto_contract.checks.mask_assertions import evaluate_spec_rule
from rfauto_contract.core.enums import CheckStatus, DeviceTopology
from rfauto_contract.core.models import (
    ContractSpec,
    DeviceCapabilities,
    NetworkData,
    SpecRuleConfig,
)
from rfauto_contract.core.ports import (
    detect_input_port,
    infer_port_alignment,
    permute_network,
)
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.core.text_io import PROGRESSIVE_ENCODINGS, decode_text_bytes
from rfauto_contract.engine.runner import diff_networks
from rfauto_contract.forensics.fault_injector import inject_fault
from rfauto_contract.integrations.cli import _configure_console_encoding, app
from rfauto_contract.integrations.mcp_server import rf_diff_sparams
from rfauto_contract.io.citifile import load_citifile
from rfauto_contract.io.mdif import load_mdif
from rfauto_contract.io.touchstone import load_touchstone, write_touchstone
from rfauto_contract.io.touchstone_fast import (
    FallbackToSkrf,
    _parse_port_impedances,
    parse_touchstone_comments,
)
from rfauto_contract.reporters.charts import extract_interactive_chart_data
from rfauto_contract.reporters.markdown_pr import render_diff_markdown
from rfauto_contract.services.datasets import DatasetCatalogService
from rfauto_contract.services.diagnosis import diagnose_network
from rfauto_contract.web.routes.inspect_routes import (
    _compute_pair_metrics,
    _compute_residual_trace,
    handle_post_inspect_route,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI = CliRunner()


def _make_5p_divider(
    freqs_hz: np.ndarray,
    *,
    in_idx: int = 4,
    arm_amp: float = 0.48,
    port_names: tuple[str, ...] = ("OUT1", "OUT2", "OUT3", "OUT4", "P0"),
    is_renormalized: bool | None = None,
    z0: np.ndarray | None = None,
    name: str = "div5",
) -> NetworkData:
    n_f = freqs_hz.size
    s = np.zeros((n_f, 5, 5), dtype=np.complex128)
    phase = np.exp(-1j * 2.0 * math.pi * freqs_hz * 80e-12)
    for k in range(5):
        s[:, k, k] = 0.08 * phase
    for k in range(5):
        if k == in_idx:
            continue
        s[:, k, in_idx] = arm_amp * phase
        s[:, in_idx, k] = arm_amp * phase
    # Weak isolation between output arms (~ -30 dB)
    for i in range(5):
        for j in range(i + 1, 5):
            if i != in_idx and j != in_idx:
                s[:, i, j] = 0.03 * phase
                s[:, j, i] = 0.03 * phase
    z0_arr = np.full(5, 50.0 + 0j, dtype=np.complex128) if z0 is None else z0
    return NetworkData(
        freq_hz=freqs_hz,
        s=s,
        z0=z0_arr,
        port_names=port_names,
        is_renormalized=is_renormalized,
        name=name,
    )


def _make_2p_line(
    freqs_hz: np.ndarray,
    s21: np.ndarray | complex,
    *,
    s11: complex = 0.05 + 0j,
    z0: float = 50.0,
    port_names: tuple[str, ...] = (),
    name: str = "line",
) -> NetworkData:
    n_f = freqs_hz.size
    s = np.zeros((n_f, 2, 2), dtype=np.complex128)
    s[:, 0, 0] = s11
    s[:, 1, 1] = s11
    s[:, 1, 0] = s21
    s[:, 0, 1] = s21
    return NetworkData(
        freq_hz=freqs_hz,
        s=s,
        z0=np.full(2, z0 + 0j, dtype=np.complex128),
        port_names=port_names,
        name=name,
    )


def test_version_180_and_dual_skill_mirrors() -> None:
    assert __version__ == "1.10.1"
    s1 = (REPO_ROOT / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    s2 = (REPO_ROOT / ".agents" / "skills" / "rfauto-contract" / "SKILL.md").read_bytes()
    assert hashlib.sha256(s1).hexdigest() == hashlib.sha256(s2).hexdigest()


def test_touchstone_comments_and_port_impedance_not_silently_50ohm(tmp_path: Path) -> None:
    # Sparse 1-based ! Port[5] = P0 and !Data is not renormalized
    names, is_ren, hdr_w = parse_touchstone_comments(
        [
            "! port[5] = P0",
            "!Data is not renormalized",
        ],
        n_ports=5,
    )
    assert names == ("", "", "", "", "P0")
    assert is_ren is False
    assert any("not renormalized" in w.lower() for w in hdr_w)

    # Constant complex ! Port Impedance in TS1 file must NOT collapse to 50+0j
    p_const = tmp_path / "imp_const.s2p"
    p_const.write_text(
        "! Port[1] = IN\n"
        "! Port[2] = OUT\n"
        "!Data is not renormalized\n"
        "! Port Impedance 75.0 -2.5  100.0 3.0\n"
        "# GHZ S RI R 50\n"
        "1.0 0.05 0.0 0.90 0.0 0.90 0.0 0.05 0.0\n"
        "2.0 0.05 0.0 0.88 0.0 0.88 0.0 0.05 0.0\n",
        encoding="utf-8",
    )
    net_c = load_touchstone(p_const)
    assert net_c.port_names == ("IN", "OUT")
    assert net_c.is_renormalized is False
    assert net_c.z0_matrix()[0, 0] == pytest.approx(75.0 - 2.5j)
    assert net_c.z0_matrix()[0, 1] == pytest.approx(100.0 + 3.0j)

    # Per-frequency complex ! Port Impedance z0(F, N)
    p_var = tmp_path / "imp_var.s2p"
    p_var.write_text(
        "! Port[1] = P_IN\n"
        "! Port[2] = P_OUT\n"
        "!Data is not renormalized\n"
        "! Port Impedance 50.0 1.0  75.0 -2.0\n"
        "! Port Impedance 52.0 2.0  78.0 -1.5\n"
        "! Port Impedance 55.0 3.0  80.0 -1.0\n"
        "# GHZ S RI R 50\n"
        "1.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        "2.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        "3.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    net_v = load_touchstone(p_var)
    assert net_v.z0.shape == (3, 2)
    assert net_v.z0[0, 0] == pytest.approx(50.0 + 1.0j)
    assert net_v.z0[1, 1] == pytest.approx(78.0 - 1.5j)
    assert net_v.z0[2, 0] == pytest.approx(55.0 + 3.0j)

    # Unparseable ! Port Impedance must raise FallbackToSkrf (never silent 50 Ohm!)
    with pytest.raises(FallbackToSkrf):
        _parse_port_impedances(["! Port Impedance 50 0 75"], n_ports=2, n_freqs=3)
    with pytest.raises(FallbackToSkrf):
        _parse_port_impedances(["! Port Impedance N/A"], n_ports=2, n_freqs=2)

    # Diagnosis emits renormalization_warning + WARN CheckResult + port_name metadata
    rep = diagnose_network(net_v)
    assert "renormalization_warning" in rep.metadata
    assert rep.metadata["is_renormalized"] is False
    by_id = {r.rule_id: r for r in rep.results}
    assert by_id["checks.forensics.renormalization"].status == CheckStatus.WARN

    # Pass through metadata across renorm, _zero_fill_unmeasured, inject_fault, permute
    ren = renormalize_network(net_c, z_ref=50.0)
    assert ren.port_names == ("IN", "OUT")
    assert ren.is_renormalized is False
    assert ren.header_warnings == net_c.header_warnings

    masked = _zero_fill_unmeasured(net_c, np.array([[True, True], [True, False]]))
    assert masked.port_names == ("IN", "OUT")
    assert masked.is_renormalized is False
    assert masked.header_warnings == net_c.header_warnings

    inj = inject_fault(net_c, "reciprocity_break", seed=7, params={"delta": 0.12})
    assert inj.network.port_names == ("IN", "OUT")
    assert inj.network.is_renormalized is False
    assert inj.network.header_warnings == net_c.header_warnings

    # port_name attached in blame_attribution and per_port_tdr
    f_tdr = np.linspace(1e9, 10e9, 16)
    s_bad = np.zeros((16, 2, 2), dtype=np.complex128)
    s_bad[:, 1, 0] = 1.2
    s_bad[:, 0, 1] = 0.2
    net_bad = NetworkData(
        freq_hz=f_tdr,
        s=s_bad,
        z0=np.full(2, 50.0 + 0j),
        port_names=("FEED_A", "LOAD_B"),
        is_renormalized=False,
    )
    rp_pas = check_passivity(net_bad)
    assert rp_pas.status == CheckStatus.FAIL
    blame_p = rp_pas.details["blame_attribution"]
    assert isinstance(blame_p, dict)
    assert blame_p["dominant_input_port_name"] == "FEED_A"
    assert blame_p["dominant_output_port_name"] == "LOAD_B"

    rp_rec = check_reciprocity(net_bad)
    assert rp_rec.status == CheckStatus.FAIL
    blame_r = rp_rec.details["blame_attribution"]
    assert isinstance(blame_r, dict)
    assert blame_r["port_pairs"][0]["port_names"] == ["FEED_A", "LOAD_B"]

    rep_bad = diagnose_network(net_bad)
    tdr_res = next(r for r in rep_bad.results if r.rule_id == "checks.tdr")
    assert tdr_res.details["per_port_tdr"][0]["port_name"] == "FEED_A"
    assert tdr_res.details["per_port_tdr"][1]["port_name"] == "LOAD_B"


def test_five_port_p0_input_charts_cli_web_metrics_and_permutation(tmp_path: Path) -> None:
    freqs = np.linspace(2e9, 6e9, 25)
    net5 = _make_5p_divider(
        freqs, in_idx=4, port_names=("", "", "", "", "P0"), name="div5_sparse"
    )
    assert detect_input_port(net5) == 4

    # Topology inference works even with ZERO port_names!
    net5_unnamed = _make_5p_divider(freqs, in_idx=4, port_names=(), name="div5_unnamed")
    assert detect_input_port(net5_unnamed) == 4

    # Charts MUST keep Port 5 (S55) and dominant transmission channel
    ch = extract_interactive_chart_data(net5)
    assert "S55" in ch["pairs"]
    assert ch["input_port"] == 5
    assert ch["dominant_pair"] == "S15"

    # Web pair metrics and residual trace honor Port 5 input
    net5_b = _make_5p_divider(
        freqs, in_idx=4, arm_amp=0.40, port_names=("OUT1", "OUT2", "OUT3", "OUT4", "P0")
    )
    net5_a = _make_5p_divider(
        freqs, in_idx=4, arm_amp=0.48, port_names=("OUT1", "OUT2", "OUT3", "OUT4", "P0")
    )
    pm = _compute_pair_metrics(net5_a, net5_b)
    assert any(row["pair"] == "S55" for row in pm)
    assert any(row["pair"] == "S15" for row in pm)
    rt = _compute_residual_trace(net5_a, net5_b)
    assert rt is not None and rt["pair"] == "S15"

    # Arbitration selects highest-energy pair (S15/S51, NOT S21!)
    arb_5 = arbitrate_solvers(net5_a, net5_b)
    assert arb_5.details["center_freq_metric_channel"] in (
        "S15",
        "S51",
        "S25",
        "S52",
        "S35",
        "S53",
        "S45",
        "S54",
    )
    assert arb_5.details["center_freq_metric_channel"] != "S21"
    assert arb_5.details["worst_mag_diff_pair"] is not None
    assert "S15" in arb_5.details["per_pair_max_mag_diff_db"]

    # Port permutation detection & alignment
    perm_order = [5, 1, 2, 3, 4]
    net5_perm = permute_network(net5_a, perm_order)
    assert net5_perm.port_names == ("P0", "OUT1", "OUT2", "OUT3", "OUT4")
    inferred = infer_port_alignment(net5_a, net5_perm)
    assert inferred == [2, 3, 4, 5, 1]
    aligned = permute_network(net5_perm, inferred)
    assert aligned.port_names == net5_a.port_names
    assert np.allclose(aligned.s, net5_a.s)

    arb_perm = arbitrate_solvers(net5_a, net5_perm)
    assert arb_perm.details["port_permutation_suspected"] is True
    assert arb_perm.details["suggested_port_map"] == [2, 3, 4, 5, 1]
    assert arb_perm.details["diagnostic_code"] == "PORT_PERMUTATION_SUSPECTED"

    # phase_balance_deg auto-detects Port 5 input on 5P divider
    rule_pb = SpecRuleConfig(
        id="pb5",
        metric="phase_balance_deg",
        band=("2 GHz", "6 GHz"),
        op="<=",
        limit="5 deg",
    )
    res_pb = evaluate_spec_rule(net5_a, rule_pb)
    assert res_pb.status == CheckStatus.PASS
    assert res_pb.measured == pytest.approx(0.0, abs=1e-6)

    # CLI inspect & inspect --init honor Port 5 input; 2-port stays Port 1
    p5 = write_touchstone(net5, tmp_path / "div5.s5p")
    r_ins = CLI.invoke(app, ["inspect", str(p5)])
    assert r_ins.exit_code == 0, r_ins.output
    ins_doc = json.loads(r_ins.stdout)
    assert ins_doc["detected_input_port"] == 5
    assert ins_doc["dominant_tx_pair"] == "S15"

    y5 = tmp_path / "div5.yaml"
    r_init5 = CLI.invoke(app, ["inspect", str(p5), "--init", "-o", str(y5)])
    assert r_init5.exit_code == 0, r_init5.output
    spec5 = yaml.safe_load(y5.read_text(encoding="utf-8"))
    assert spec5["specs"][0]["port_in"] == 5
    assert spec5["specs"][0]["port_out"] == 5
    assert spec5["specs"][1]["port_in"] == 5

    # Ordinary 2-port unchanged
    p2 = write_touchstone(_make_2p_line(freqs, 0.9), tmp_path / "line2.s2p")
    y2 = tmp_path / "line2.yaml"
    assert CLI.invoke(app, ["inspect", str(p2), "--init", "-o", str(y2)]).exit_code == 0
    spec2 = yaml.safe_load(y2.read_text(encoding="utf-8"))
    assert spec2["specs"][0]["id"] == "port1_match"
    assert spec2["specs"][0]["port_in"] == 1
    assert spec2["specs"][1]["port_out"] == 2
    assert spec2["specs"][1]["port_in"] == 1

    # Web YAML export honors detected Port 5 input
    ds_svc = DatasetCatalogService(tmp_path)
    code, _, body = handle_post_inspect_route(
        "/api/export",
        {
            "filename": "div5.s5p",
            "content": p5.read_text(encoding="utf-8"),
            "format": "yaml",
        },
        ds_svc,
    ) or (0, "", b"")
    assert code == 200
    exp_spec = yaml.safe_load(json.loads(body)["content"])
    assert exp_spec["specs"][0]["port_in"] == 5

    # CAM signoff warns on permuted port_names
    p5_a = write_touchstone(net5_a, tmp_path / "div5_a.s5p")
    p5_perm = write_touchstone(net5_perm, tmp_path / "div5_perm.s5p")
    cam_rep = evaluate_cam_signoff(
        CamSignoffManifest(design_name="perm_check"),
        cad_snp_path=p5_a,
        cam_snp_path=p5_perm,
    )
    snp_res = cam_rep["results"][0]
    assert snp_res["details"]["port_permutation_suspected"] is True
    assert "PORT_PERMUTATION_SUSPECTED" in snp_res["message"]


def test_bidirectional_symmetric_diff_and_pass_fail_matrix(tmp_path: Path) -> None:
    freqs = np.linspace(1e9, 5e9, 21)
    # Net A passes S21 >= -2 dB everywhere; Net B dips to -6 dB in [2.6, 3.4] GHz
    s21_a = np.full(freqs.size, 0.90, dtype=np.complex128)  # ~ -0.9 dB
    s21_b = np.full(freqs.size, 0.90, dtype=np.complex128)
    dip = (freqs >= 2.6e9) & (freqs <= 3.4e9)
    s21_b[dip] = 0.50  # ~ -6.0 dB
    net_a = _make_2p_line(freqs, s21_a, port_names=("IN", "OUT"), name="a")
    net_b = _make_2p_line(freqs, s21_b, port_names=("IN", "OUT"), name="b")

    spec = ContractSpec(
        name="sym_diff_spec",
        device=DeviceCapabilities(passive=True, reciprocal=True, num_ports=2),
        specs=[
            SpecRuleConfig(
                id="il_min",
                metric="s_db",
                port_out=2,
                port_in=1,
                band=("1 GHz", "5 GHz"),
                op=">=",
                limit="-2 dB",
            )
        ],
    )

    d_ab = diff_networks(net_a, net_b, spec, symmetric=True)
    d_ba = diff_networks(net_b, net_a, spec, symmetric=True)
    assert d_ab["bidirectional_status"] == d_ba["bidirectional_status"] == "DISAGREE"
    assert d_ab["any_disagreement"] is d_ba["any_disagreement"] is True
    assert d_ab["diff_status"] == d_ba["diff_status"] == "DISAGREE"

    m_ab = d_ab["pass_fail_matrix"]
    m_ba = d_ba["pass_fail_matrix"]
    assert m_ab["both_pass"] == m_ba["both_pass"]
    assert m_ab["both_fail"] == m_ba["both_fail"]
    assert m_ab["only_base_pass"] == m_ba["only_candidate_pass"]
    assert m_ab["only_candidate_pass"] == m_ba["only_base_pass"]
    assert m_ab["only_base_pass"] == int(np.sum(dip))
    assert m_ab["disagreement_bands_ghz"] == m_ba["disagreement_bands_ghz"]
    assert len(m_ab["disagreement_bands_ghz"]) == 1
    assert m_ab["worst_port_pair"] == m_ba["worst_port_pair"] == "S21"
    assert m_ab["worst_disagreement_freq_hz"] == m_ba["worst_disagreement_freq_hz"]

    md = render_diff_markdown(d_ab)
    assert "Pass/Fail Disagreement Matrix" in md
    assert "DISAGREE" in md

    # CLI symmetric exit codes MUST match for diff A B and diff B A
    pa = write_touchstone(net_a, tmp_path / "a.s2p")
    pb = write_touchstone(net_b, tmp_path / "b.s2p")
    py = tmp_path / "spec.yaml"
    py.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")

    r_sym_ab = CLI.invoke(app, ["diff", str(pa), str(pb), "--contract", str(py), "--symmetric"])
    r_sym_ba = CLI.invoke(app, ["diff", str(pb), str(pa), "--contract", str(py), "--symmetric"])
    assert r_sym_ab.exit_code == r_sym_ba.exit_code == 1

    r_dis_ab = CLI.invoke(
        app, ["diff", str(pa), str(pb), "--contract", str(py), "--fail-on-disagreement"]
    )
    r_dis_ba = CLI.invoke(
        app, ["diff", str(pb), str(pa), "--contract", str(py), "--fail-on-disagreement"]
    )
    assert r_dis_ab.exit_code == r_dis_ba.exit_code == 1

    # Default backward-compatible behavior: B -> A improved margin stays exit 0
    r_def_ba = CLI.invoke(app, ["diff", str(pb), str(pa), "--contract", str(py)])
    assert r_def_ba.exit_code == 0

    # Auto-align ports and explicit --port-map
    net_b_swap = permute_network(net_b, [2, 1])
    pb_swap = write_touchstone(net_b_swap, tmp_path / "b_swap.s2p")
    r_auto = CLI.invoke(
        app,
        ["diff", str(pa), str(pb_swap), "--contract", str(py), "--auto-align-ports"],
    )
    assert json.loads(r_auto.stdout)["port_alignment_applied"]["mode"] == "auto_by_port_names"
    r_pmap = CLI.invoke(
        app,
        ["diff", str(pa), str(pb_swap), "--contract", str(py), "--port-map", "2,1"],
    )
    assert json.loads(r_pmap.stdout)["port_alignment_applied"]["mode"] == "explicit"

    # MCP rf_diff_sparams exposes new threshold & symmetry args
    mcp_div = rf_diff_sparams(str(pa), str(pb), max_mag_diff_db=1.0)
    assert mcp_div["exit_code"] == 1 and mcp_div["is_error"] is True
    mcp_fod = rf_diff_sparams(str(pa), str(pb), fail_on_divergence=True)
    assert mcp_fod["exit_code"] == 1
    mcp_sym_ab = rf_diff_sparams(str(pa), str(pb), str(py), symmetric=True)
    mcp_sym_ba = rf_diff_sparams(str(pb), str(pa), str(py), symmetric=True)
    assert mcp_sym_ab["exit_code"] == mcp_sym_ba["exit_code"] == 1


def test_multidot_filename_chinese_gbk_encoding_and_console(tmp_path: Path) -> None:
    # Multi-dot filename foo_s0.75.s2p inside Chinese subdirectory with Chinese port names
    sub = tmp_path / "测试目录_滤波器"
    sub.mkdir()
    out_file = sub / "foo_s0.75.s2p"
    freqs = np.linspace(1e9, 3e9, 5)
    net = _make_2p_line(
        freqs,
        0.92,
        port_names=("输入端口", "输出端口"),
        name="多点文件名测试器件",
    )
    written = write_touchstone(net, out_file)
    assert written == out_file.resolve()
    assert written.name == "foo_s0.75.s2p"
    assert written.is_file()

    reloaded = load_touchstone(written)
    assert reloaded.n_ports == 2 and reloaded.n_freqs == 5
    assert reloaded.port_names == ("输入端口", "输出端口")
    assert np.allclose(reloaded.s, net.s, atol=1e-7)

    # GBK-encoded ! Port[k] comments in Touchstone, TS 2.1, CITIfile, and MDIF
    gbk_s2p = tmp_path / "gbk_ports.s2p"
    gbk_s2p.write_bytes(
        (
            "! 中文注释\n"
            "! Port[1] = 输入\n"
            "! Port[2] = 输出\n"
            "# GHZ S RI R 50\n"
            "1.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
        ).encode("gb18030")
    )
    net_gbk = load_touchstone(gbk_s2p)
    assert net_gbk.port_names == ("输入", "输出")

    gbk_ts = tmp_path / "gbk21.ts"
    gbk_ts.write_bytes(
        (
            "! Port[1] = 端口一\n"
            "! Port[2] = 端口二\n"
            "[Version] 2.1\n"
            "# GHZ S RI R 50\n"
            "[Number of Ports] 2\n"
            "[Two-Port Data Order] 21_12\n"
            "[Number of Frequencies] 1\n"
            "[Network Data]\n"
            "1.0 0.0 0.0 0.9 0.0 0.9 0.0 0.0 0.0\n"
            "[End]\n"
        ).encode("gb18030")
    )
    assert load_touchstone(gbk_ts).port_names == ("端口一", "端口二")

    gbk_cti = tmp_path / "gbk.cti"
    gbk_cti.write_bytes(
        (
            "CITIFILE A.01.00\n"
            "NAME 中文网络\n"
            "VAR FREQ MAG 2\n"
            "DATA S[1,1] RI\n"
            "VAR_LIST_BEGIN\n1e9\n2e9\nVAR_LIST_END\n"
            "BEGIN\n0.1,0.0\n0.2,0.0\nEND\n"
        ).encode("gb18030")
    )
    assert load_citifile(gbk_cti).name == "中文网络"

    gbk_mdf = tmp_path / "gbk.mdf"
    gbk_mdf.write_bytes(
        (
            "! 中文MDIF\n"
            "# GHZ S RI R 50\n"
            "VAR x(real) = 1.0\n"
            "BEGIN b0\n"
            "% f S[1,1](complex)\n"
            "1.0 0.1 0.0\n"
            "END\n"
        ).encode("gb18030")
    )
    assert len(load_mdif(gbk_mdf).blocks) == 1

    # Direct decode_text_bytes progressive fallback check
    assert (
        decode_text_bytes("射频测试".encode("gb18030"), fallback_encodings=PROGRESSIVE_ENCODINGS)
        == "射频测试"
    )

    # _configure_console_encoding must not raise on captured/custom streams
    _configure_console_encoding()


def test_topology_class_synonyms_and_subtype() -> None:
    cases: dict[str, DeviceTopology] = {
        "power_divider": DeviceTopology.DIVIDER,
        "Power-Divider": DeviceTopology.DIVIDER,
        "wilkinson": DeviceTopology.DIVIDER,
        "splitter": DeviceTopology.DIVIDER,
        "combiner": DeviceTopology.DIVIDER,
        "hybrid": DeviceTopology.COUPLER,
        "balun": DeviceTopology.COUPLER,
        "directional_coupler": DeviceTopology.COUPLER,
        "bpf": DeviceTopology.FILTER,
        "lpf": DeviceTopology.FILTER,
        "hpf": DeviceTopology.FILTER,
        "diplexer": DeviceTopology.FILTER,
        "duplexer": DeviceTopology.FILTER,
        "resonator": DeviceTopology.FILTER,
        "amplifier": DeviceTopology.LNA,
        "amp": DeviceTopology.LNA,
        "tline": DeviceTopology.INTERCONNECT,
        "microstrip": DeviceTopology.INTERCONNECT,
        "waveguide": DeviceTopology.INTERCONNECT,
        "attenuator": DeviceTopology.GENERIC,
        "switch": DeviceTopology.GENERIC,
        "phase_shifter": DeviceTopology.GENERIC,
    }
    for raw_name, expected in cases.items():
        dev = DeviceCapabilities(
            passive=True,
            reciprocal=True,
            num_ports=2,
            topology_class=raw_name,  # type: ignore[arg-type]
        )
        assert dev.topology_class == expected
        assert dev.topology_subtype == raw_name.strip().lower().replace("-", "_").replace(" ", "_")

    # Canonical value leaves topology_subtype=None; unknown key still forbidden
    dev_canon = DeviceCapabilities(
        passive=True, reciprocal=True, num_ports=2, topology_class=DeviceTopology.FILTER
    )
    assert dev_canon.topology_subtype is None
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DeviceCapabilities(
            passive=True,
            reciprocal=True,
            num_ports=2,
            topology_class="power_divider",  # type: ignore[arg-type]
            unknown_extra_key=123,  # type: ignore[call-arg]
        )
