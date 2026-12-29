"""Full-stack contract, static CSS/ID/i18n integrity, fuzz & concurrency regression tests."""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rfauto_contract.bounds.analytical_bounds import compute_coax_z0_ohm
from rfauto_contract.bounds.registry import create_default_bound_registry
from rfauto_contract.core.enums import CheckStatus
from rfauto_contract.core.models import ContractSpec
from rfauto_contract.engine.cache import ResultCache
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.services.pareto import PARETO_RULE_KEYS, compute_pareto_curve
from rfauto_contract.services.presets import BOUND_PRESETS
from rfauto_contract.web.api import handle_api_request
from rfauto_contract.web.i18n import I18N, RULE_FORMS

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = REPO_ROOT / "src" / "rfauto_contract" / "web" / "static"
DATASET_DIR = REPO_ROOT / "datasets" / "real_world"


def _defined_css_classes() -> set[str]:
    classes: set[str] = set()
    for name in ("tokens.css", "components.css", "layout.css"):
        txt = (STATIC_DIR / name).read_text(encoding="utf-8")
        # Strip comments before scanning selectors.
        txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        for m in re.finditer(r"\.([a-zA-Z_][a-zA-Z0-9_-]*)", txt):
            classes.add(m.group(1))
    return classes


def test_zero_undefined_css_classes_and_missing_ids_or_i18n() -> None:
    defined = _defined_css_classes()
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js_files = sorted(STATIC_DIR.glob("*.js"))
    assert len(js_files) >= 11

    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    missing_css: list[tuple[str, str]] = []
    missing_ids: list[tuple[str, str]] = []
    missing_i18n: list[tuple[str, str]] = []

    def _check_classes(src_name: str, text: str) -> None:
        for attr in re.findall(r'class="([^"]+)"', text):
            for tok in attr.split():
                # Skip template expressions and js-* behavioral hooks.
                if "${" in tok or tok.startswith("js-"):
                    continue
                if tok.startswith(("nx-", "rf-", "guide-")) and tok not in defined:
                    # Skip dynamic class prefixes ending with '-' or '--'.
                    if tok.endswith("-"):
                        continue
                    missing_css.append((src_name, tok))

    _check_classes("index.html", html)
    for key in re.findall(r'data-i18n(?:-ph)?="([^"]+)"', html):
        if key not in I18N:
            missing_i18n.append(("index.html", key))

    for jf in js_files:
        txt = jf.read_text(encoding="utf-8")
        _check_classes(jf.name, txt)
        for m in re.finditer(r'\$\("([a-zA-Z0-9_-]+)"\)', txt):
            el_id = m.group(1)
            # Dynamically created buttons in view_home.js are attached right after innerHTML.
            if el_id in ("demoOpenFullBtn", "demoCollapseBtn"):
                continue
            if el_id not in html_ids:
                missing_ids.append((jf.name, el_id))
        for m in re.finditer(r'\bt\("([a-zA-Z0-9_]+)"\)', txt):
            k = m.group(1)
            if k not in I18N:
                missing_i18n.append((jf.name, k))

    assert not missing_css, f"Undefined CSS classes: {sorted(set(missing_css))}"
    assert not missing_ids, f"Missing HTML IDs: {sorted(set(missing_ids))}"
    assert not missing_i18n, f"Missing i18n keys: {sorted(set(missing_i18n))}"


def test_all_40_rules_have_forms_aligned_with_presets() -> None:
    reg = create_default_bound_registry()
    keys = [rid.removeprefix("bounds.") for rid in reg.list_rule_ids()]
    assert len(keys) == 41
    assert set(RULE_FORMS.keys()) == set(keys)
    for key in keys:
        _, preset_cfg = BOUND_PRESETS[key]
        fields = RULE_FORMS[key]
        assert len(fields) >= 2, f"Form for {key} has < 2 fields"
        for f in fields:
            assert f["key"] in preset_cfg, f"{key} form field {f['key']!r} not in BOUND_PRESETS"


def test_fullstack_api_payload_contracts() -> None:
    def _call(method: str, path: str, body: dict[str, object] | None = None) -> tuple[int, dict]:
        raw = json.dumps(body).encode("utf-8") if body is not None else b""
        st, _, resp = handle_api_request(method, path, "", raw, DATASET_DIR)
        return st, json.loads(resp.decode("utf-8"))

    # 1. /api/diagnose on 4-port includes sdd22_db in mixed_mode.
    st4, d4 = _call("POST", "/api/diagnose", {"dataset": "Agilent_E5071B.s4p"})
    assert st4 == 200
    mm = d4["charts"]["mixed_mode"]
    for key in ("sdd11_db", "sdd21_db", "scd21_db", "sdd22_db"):
        assert key in mm and len(mm[key]) == len(d4["charts"]["freq_ghz"])

    # 2. /api/diagnose on BFU520 includes noise arrays & root_causes[].next_actions.
    st_b, db = _call(
        "POST",
        "/api/diagnose",
        {"dataset": "BFU520_05V0_010mA_NF_SP.s2p", "origin": "vna_measurement"},
    )
    assert st_b == 200
    assert db["charts"]["noise"]["freq_ghz"]
    assert db["charts"]["noise"]["fmin_db"]
    for cause in db["report"]["metadata"]["root_causes"]:
        assert "next_actions" in cause

    # 3. /api/lmatch exact contract + 422 on bad inputs.
    st_lm, lm = _call("POST", "/api/lmatch", {"dataset": "data_ring_slot.s2p", "freq_ghz": 86.0})
    assert st_lm == 200 and lm["feasible"] is True
    assert "s11_before_db_at_f0" in lm and "s11_before_db" in lm
    sol0 = lm["solutions"][0]
    for k in ("topology_label_zh", "topology_label_en", "loaded_q", "s11_after_db"):
        assert k in sol0
    bad_lm = _call("POST", "/api/lmatch", {"dataset": "data_ring_slot.s2p", "freq_ghz": "bad"})
    assert bad_lm[0] == 422
    assert _call("POST", "/api/lmatch", {"dataset": "data_ring_slot.s2p", "z0_ohm": 0})[0] == 422

    # 4. /api/diff detects pure port reference-plane delay offset accurately.
    st_df, df = _call(
        "POST",
        "/api/diff",
        {
            "base": {
                "dataset": "physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_primary.s2p"
            },
            "candidate": {
                "dataset": (
                    "physics_corpus/dual_solver_pairs/pair_01_port_delay_offset_secondary.s2p"
                )
            },
            "arbitrate": True,
        },
    )
    assert st_df == 200
    det = df["arbitration"]["details"]
    assert det["diagnostic_code"] == "PORT_REFERENCE_OFFSET_OR_FLIP"
    assert abs(det["port_delays_ps"][1] + 4.0) < 0.05

    # 5. /api/verify includes mask pair label for S21.
    yml = (
        'schema_version: "0.1"\nname: "S21 Mask Test"\n'
        "device: {passive: true, reciprocal: true, num_ports: 2}\n"
        "specs:\n"
        '  - {id: s21_m, metric: s_db, port_out: 2, port_in: 1, '
        'band: ["83 GHz", "90 GHz"], op: ">=", limit: "-20 dB"}\n'
        "forensics: {check_passivity: false, check_reciprocity: false, check_causality: false}\n"
    )
    st_v, rv = _call("POST", "/api/verify", {"contract_yaml": yml, "dataset": "data_ring_slot.s2p"})
    assert st_v == 200
    assert rv["charts"]["masks"][0]["pair"] == "S21"

    # 6. Bound failure triggers HARD_PHYSICS_BOUND_VIOLATION in root_causes.
    spec_bad = ContractSpec.model_validate(
        {
            "schema_version": "0.1",
            "name": "3p_bad",
            "device": {"passive": True, "reciprocal": True, "num_ports": 3},
            "bounds": {
                "lossless_reciprocal_3port": {
                    "lossless_ideal": True,
                    "all_ports_matched": True,
                }
            },
        }
    )
    rep_bad = ContractRunner().run_in_memory(spec_bad, bounds_only=True)
    codes = {c["code"] for c in rep_bad.metadata["root_causes"]}
    assert "HARD_PHYSICS_BOUND_VIOLATION" in codes

    # 7. /api/cascade rejects overflow gains cleanly with HTTP 422.
    st_c, _ = _call(
        "POST",
        "/api/cascade",
        {"stages": [{"name": "A", "gain_db": 1e5, "nf_db": 3, "iip3_dbm": 10}]},
    )
    assert st_c == 422


def test_all_40_bounds_and_27_pareto_edge_fuzz_and_coax_z0_label() -> None:
    reg = create_default_bound_registry()
    runner = ContractRunner()
    for rid in reg.list_rule_ids():
        k = rid.removeprefix("bounds.")
        dev, cfg = BOUND_PRESETS[k]
        f_defs = RULE_FORMS[k]
        for mode in ("empty", "zeros", "negatives", "bad_strings"):
            if mode == "empty":
                test_cfg: dict[str, object] = {}
            else:
                test_cfg = dict(cfg)
                for fd in f_defs:
                    fk = str(fd["key"])
                    if fd["type"] == "number":
                        test_cfg[fk] = (
                            0 if mode == "zeros" else (-10 if mode == "negatives" else "bad")
                        )
                    elif fd["type"] == "text":
                        test_cfg[fk] = (
                            "0"
                            if mode == "zeros"
                            else ("-5 GHz" if mode == "negatives" else "bad_unit")
                        )
            spec = ContractSpec.model_validate(
                {"schema_version": "0.1", "name": k, "device": dev, "bounds": {k: test_cfg}}
            )
            rep = runner.run_in_memory(spec, base_dir=DATASET_DIR, bounds_only=True)
            json.dumps(rep.model_dump(mode="json"), allow_nan=False)
            assert rep.results[0].status in (
                CheckStatus.PASS,
                CheckStatus.FAIL,
                CheckStatus.WARN,
                CheckStatus.OUT_OF_SCOPE,
                CheckStatus.ERROR,
            )
            if k in PARETO_RULE_KEYS:
                curve = compute_pareto_curve(k, test_cfg)
                json.dumps(curve, allow_nan=False)

    # Verify coax TE11 Pareto design-point Z0 label matches exact geometry.
    c_te11 = compute_pareto_curve(
        "coax_te11_cutoff",
        {"inner_r": "0.635 mm", "outer_r": "1.46 mm", "er": 1.0, "freq_max": "40 GHz"},
    )
    assert c_te11 is not None
    expected_z0 = compute_coax_z0_ohm(0.635e-3, 1.46e-3, er=1.0)
    assert math.isclose(expected_z0, 49.948, abs_tol=0.05)
    assert f"{expected_z0:.1f}" in c_te11["design_point"]["label"]


def test_result_cache_atomic_concurrent_writes(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache")

    def _worker(i: int) -> bool:
        key = cache.make_key("deadbeef", {"i": i})
        payload = {"idx": i, "blob": "x" * 2048}
        cache.put(key, payload)
        got = cache.get(key)
        return got == payload

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(40)))
    assert all(results)
    assert not list((tmp_path / "cache").rglob("*.tmp"))
