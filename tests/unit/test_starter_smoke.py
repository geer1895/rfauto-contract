"""Initial smoke tests verifying starter skeleton models and unit parsing."""

from pathlib import Path

import yaml

from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.units import parse_frequency_hz, parse_length_m, parse_time_s


def test_unit_parsers_basic() -> None:
    assert parse_frequency_hz("3.5 GHz") == 3.5e9
    assert parse_frequency_hz("450 MHz") == 4.5e8
    assert abs(parse_length_m("20 um") - 20e-6) < 1e-12
    assert abs(parse_length_m("10 mil") - 254e-6) < 1e-12
    assert abs(parse_time_s("1.5 ns") - 1.5e-9) < 1e-18


def test_example_contracts_validate_against_pydantic() -> None:
    examples_root = Path(__file__).resolve().parents[2] / "examples"
    yaml_files = sorted(examples_root.glob("*/rf-contract.yaml"))
    assert len(yaml_files) >= 4
    for path in yaml_files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        spec = ContractSpec.model_validate(raw)
        assert spec.schema_version == "0.1"
        assert spec.name


def test_check_result_structure() -> None:
    res = CheckResult(
        rule_id="passband_rl",
        category="spec",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.FAIL,
        measured=-12.4,
        limit=-15.0,
        margin=-2.6,
        units="dB",
        worst_freq_hz=3.42e9,
        remediation_hint="Return loss exceeds -15 dB limit by 2.6 dB at 3.42 GHz.",
    )
    assert res.margin == -2.6
