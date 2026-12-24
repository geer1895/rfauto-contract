"""Unit tests for v1.1.0 L-match synthesis, 15 Pareto curves, and 2-port stability/noise JSON."""

from __future__ import annotations

import json
import math
from pathlib import Path

from rfauto_contract.io.touchstone import load_touchstone
from rfauto_contract.reporters.charts import extract_interactive_chart_data
from rfauto_contract.services.catalog import RuleCatalogService, compute_pareto_curve
from rfauto_contract.services.matching import synthesize_l_match

DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "real_world"


def test_lmatch_exact_cancellation_on_real_datasets() -> None:
    for fname, freq_ghz in (
        ("BFU520_05V0_010mA_NF_SP.s2p", 1.0),
        ("data_ring_slot.s2p", 86.0),
    ):
        net = load_touchstone(DATASET_DIR / fname)
        res = synthesize_l_match(net, freq_hz=freq_ghz * 1e9, z0_ohm=50.0, port=1)
        assert res["feasible"] is True, f"Expected feasible L-match for {fname}: {res}"
        assert len(res["solutions"]) >= 1
        for sol in res["solutions"]:
            assert sol["s11_after_db_at_f0"] <= -60.0, (
                f"Poor match at f0 for {fname}/{sol['id']}: {sol['s11_after_db_at_f0']}"
            )
            assert sol["arc1"], "Expected non-empty Smith arc1"
            end_arc = sol["arc2"][-1] if sol["arc2"] else sol["arc1"][-1]
            assert math.hypot(end_arc["re"], end_arc["im"]) < 1e-2
            for key in ("shunt_at_load", "series_elem", "shunt_at_source"):
                comp = sol[key]
                if comp is not None:
                    assert comp["value"] > 0.0
                    assert comp["unit"] in ("nH", "pF")
        # Must strictly serialize with allow_nan=False
        json.dumps(res, allow_nan=False)


def test_all_15_pareto_curves_return_valid_json_and_design_points() -> None:
    bounds = RuleCatalogService().list_bounds()
    pareto_rules = [b for b in bounds if b["has_pareto"]]
    assert len(pareto_rules) == 27

    for b in pareto_rules:
        key = b["short_key"]
        curve = compute_pareto_curve(key, b["preset_config"])
        assert curve is not None, f"Missing Pareto curve for {key}"
        assert len(curve["x"]) >= 8
        assert len(curve["series"]) >= 1
        for ser in curve["series"]:
            assert len(ser["y"]) == len(curve["x"])
            assert all(math.isfinite(float(v)) for v in ser["y"])
        assert curve.get("design_point") is not None, f"Missing design_point for {key}"
        dp = curve["design_point"]
        assert math.isfinite(float(dp["x"])) and math.isfinite(float(dp["y"]))
        json.dumps(curve, allow_nan=False)


def test_extract_interactive_chart_data_two_port_and_noise_circles_nan_free() -> None:
    net = load_touchstone(DATASET_DIR / "BFU520_05V0_010mA_NF_SP.s2p")
    ch = extract_interactive_chart_data(net)
    assert "two_port" in ch
    tp = ch["two_port"]
    n = len(ch["freq_ghz"])
    for k in ("k", "mu", "mu_prime", "msg_db", "mag_db", "mason_u_db"):
        assert len(tp[k]) == n
    assert len(tp["stability_circles"]["cs_re"]) == n
    assert len(ch["noise_circles"]) == n
    assert len(ch["noise_circles"][0]) == 3
    # Strict JSON check forbids NaN/Infinity tokens
    json.dumps(ch, allow_nan=False)
