"""Wave 3 tests: plugin MetricRegistry, services layer, and modular charts extractor."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rfauto_contract.checks import (
    create_default_metric_registry,
    evaluate_spec_rule,
)
from rfauto_contract.core.enums import CheckStatus, ComparisonOp
from rfauto_contract.core.models import NetworkData, SpecRuleConfig
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io import load_touchstone
from rfauto_contract.reporters.charts import extract_interactive_chart_data
from rfauto_contract.reporters.markdown_pr import diff_reports
from rfauto_contract.services import (
    DatasetCatalogService,
    RuleCatalogService,
)

DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"


def test_metric_registry_plugin_and_new_metrics() -> None:
    reg = create_default_metric_registry()
    names = {m.name for m in reg.list_metrics()}
    assert len(names) >= 26
    assert {"return_loss_db", "icr_db", "phase_unwrap_deg"} <= names

    # Register a custom user metric plugin without touching core code.
    reg.register(
        "custom_s21_offset",
        lambda net, rule, mask, _p: (
            np.asarray(np.abs(net.s[mask, 1, 0]) + 1.0, dtype=np.float64),
            float(rule.limit),
            "lin",
        ),
        category="custom",
        units="lin",
    )
    freqs = np.linspace(1e9, 4e9, 21)
    s = np.zeros((21, 3, 3), dtype=np.complex128)
    s[:, 0, 0] = 0.1
    s[:, 1, 0] = 0.8 * np.exp(-1j * 2 * np.pi * freqs * 0.2e-9)
    s[:, 2, 0] = 0.01  # -40 dB crosstalk
    net = NetworkData(freq_hz=freqs, s=s, z0=np.full(3, 50.0, dtype=np.complex128))

    r_rl = evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="rl",
            metric="return_loss_db",
            port_out=1,
            port_in=1,
            band=("1 GHz", "4 GHz"),
            op=ComparisonOp.GE,
            limit="15 dB",
        ),
    )
    assert r_rl.status == CheckStatus.PASS
    r_icr = evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="icr",
            metric="icr_db",
            port_out=2,
            port_in=1,
            band=("1 GHz", "4 GHz"),
            op=ComparisonOp.GE,
            limit="30 dB",
        ),
    )
    assert r_icr.status == CheckStatus.PASS
    r_ph = evaluate_spec_rule(
        net,
        SpecRuleConfig(
            id="ph",
            metric="phase_unwrap_deg",
            port_out=2,
            port_in=1,
            band=("1 GHz", "4 GHz"),
            op=ComparisonOp.LE,
            limit="10 deg",
        ),
    )
    assert r_ph.status == CheckStatus.PASS


def test_services_catalog_verification_and_chart_data(tmp_path: Path) -> None:
    cat = RuleCatalogService().summary()
    assert cat["bounds_count"] == 40
    assert cat["metrics_count"] >= 26

    ds = DatasetCatalogService(DATASET_DIR)
    listing = ds.list_datasets(query="bfu520")
    assert listing["total_available"] >= 2500
    assert listing["matched"] >= 1
    assert ds.resolve_dataset_file("BFU520_05V0_010mA_NF_SP.s2p").exists()

    runner = ContractRunner()
    ex = Path(__file__).resolve().parents[2] / "examples" / "active_lna_small_signal"
    r1 = runner.run_file(ex / "rf-contract.yaml")
    r2 = runner.run_file(ex / "rf-contract.yaml")
    assert r1.exit_code == 0 and r2.exit_code == 0
    assert diff_reports(r1, r2)["any_regression"] is False

    bfu = load_touchstone(DATASET_DIR / "BFU520_05V0_010mA_NF_SP.s2p")
    cd = extract_interactive_chart_data(bfu)
    assert "freq_ghz" in cd and "s21_db" in cd and "gamma_opt_re" in cd and "tdr_ps" in cd


def test_web_api_builtin_demo_fallback_without_datasets_dir(tmp_path: Path) -> None:
    import json

    from rfauto_contract.web.api import handle_api_request

    missing = tmp_path / "does_not_exist"
    st, _, body = handle_api_request("GET", "/api/showcase", "", b"", datasets_dir=missing)
    assert st == 200
    items = json.loads(body)["items"]
    assert len(items) == 3
    assert items[0]["filename"].startswith("__builtin_")

    # Diagnosing each built-in demo network succeeds without any on-disk dataset folder
    for it in items:
        payload = json.dumps({"dataset": it["filename"], "origin": it["origin"]}).encode("utf-8")
        st_d, _, body_d = handle_api_request(
            "POST", "/api/diagnose", "", payload, datasets_dir=missing
        )
        assert st_d == 200
        data_d = json.loads(body_d)
        assert "report" in data_d and "charts" in data_d
