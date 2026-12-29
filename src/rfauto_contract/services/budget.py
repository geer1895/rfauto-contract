"""System-level cascaded RF link budget service (Gain / NF / IIP3 / IP1dB / SFDR / MDS / EVM / ADC).

Strictly reuses SymPy-verified bound functions with zero duplicated formulas and honest
``OUT_OF_SCOPE`` abstention when required active-stage parameters are omitted.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from rfauto_contract.bounds.analytical_bounds import (
    EXACT_CUBIC_IIP3_MINUS_IP1DB_DB,
    IEEE_T0_K,
    compute_adc_enob_ceiling,
    compute_cascaded_iip3_dbm,
    compute_cubic_iip3_from_p1db_dbm,
    compute_evm_floor_pct,
    compute_friis_nf_db,
    compute_fspl_db,
    compute_mds_sensitivity_dbm,
    compute_passive_loss_noise_factor,
    compute_sfdr_db,
    compute_shannon_capacity_bps,
)
from rfauto_contract.bounds.stability_circles import (
    compute_load_mismatch_mobius_envelope as compute_load_mismatch_mobius_envelope,
)
from rfauto_contract.bounds.stability_circles import (
    max_load_vswr_for_s11_limit as max_load_vswr_for_s11_limit,
)
from rfauto_contract.core.enums import CheckStatus, DeviceTopology, VerdictTier
from rfauto_contract.core.models import CheckResult, ContractSpec
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.core.units import (
    db_to_linear_power,
    linear_power_to_db,
    parse_band_hz,
    parse_db,
    parse_frequency_hz,
    parse_length_m,
    parse_time_s,
)
from rfauto_contract.core.units import parse_angle_deg as _parse_deg
from rfauto_contract.core.units import parse_gain_dbi as _parse_dbi
from rfauto_contract.core.units import parse_percent_points as _parse_pct
from rfauto_contract.core.units import parse_power_dbm as _parse_dbm
from rfauto_contract.io.rfpack import load_rfpack
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone

StageKind = Literal["antenna", "filter", "lna", "attenuator", "mixer", "pa", "adc"]
PASSIVE_STAGE_KINDS: frozenset[str] = frozenset({"antenna", "filter", "attenuator"})
ACTIVE_STAGE_KINDS: frozenset[str] = frozenset({"lna", "mixer", "pa", "adc"})

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("_", name.strip().lower()).strip("_")
    return slug or "stage"


def _resolve_center_freq_hz(
    freq: str | float | None, band: tuple[str | float, str | float] | None
) -> float | None:
    if freq is not None:
        return parse_frequency_hz(freq)
    if band is not None:
        lo, hi = parse_band_hz(band)
        return 0.5 * (lo + hi)
    return None


def _resolve_bandwidth_hz(
    bandwidth: str | float | None, band: tuple[str | float, str | float] | None
) -> float | None:
    if bandwidth is not None:
        return parse_frequency_hz(bandwidth)
    if band is not None:
        lo, hi = parse_band_hz(band)
        return hi - lo
    return None


class StageSpec(BaseModel):
    """Single stage in a cascaded RF transmit/receive link budget."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    kind: StageKind
    gain_db: str | float | None = None
    loss_db: str | float | None = None
    nf_db: str | float | None = None
    iip3_dbm: str | float | None = None
    oip3_dbm: str | float | None = None
    ip1db_dbm: str | float | None = None
    op1db_dbm: str | float | None = None
    temp_k: float | None = Field(default=None, gt=0.0)
    n_bits: float | None = Field(default=None, gt=0.0)
    jitter_s: float | None = Field(default=None, ge=0.0)
    jitter: str | float | None = None
    full_scale_dbm: str | float | None = None
    f_in: str | float | None = None
    f_s: str | float | None = None
    band: tuple[str | float, str | float] | None = None
    memoryless_cubic_compressive: bool = False
    sparam_path: str | None = None
    rfpack_path: str | None = None
    in_port: int = Field(default=1, ge=1)
    out_port: int = Field(default=2, ge=1)
    eval_freq: str | float | None = None
    z_source_ohm: float = Field(default=50.0, gt=0.0)

    @field_validator("eval_freq")
    @classmethod
    def _val_eval_freq(cls, value: str | float | None) -> str | float | None:
        if value is not None and parse_frequency_hz(value) <= 0.0:
            raise ValueError(f"eval_freq must be strictly positive, got {value!r}")
        return value

    @field_validator("z_source_ohm")
    @classmethod
    def _val_z_source(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"z_source_ohm must be finite, got {value!r}")
        return value

    @field_validator("band")
    @classmethod
    def _val_band(
        cls, value: tuple[str | float, str | float] | None
    ) -> tuple[str | float, str | float] | None:
        if value is not None:
            parse_band_hz(value)
        return value

    @field_validator("f_in", "f_s")
    @classmethod
    def _val_f_in(cls, value: str | float | None) -> str | float | None:
        if value is not None and parse_frequency_hz(value) <= 0.0:
            raise ValueError(f"frequency must be strictly positive, got {value!r}")
        return value

    @field_validator("jitter")
    @classmethod
    def _val_jitter(cls, value: str | float | None) -> str | float | None:
        if value is not None and parse_time_s(value) < 0.0:
            raise ValueError(f"jitter must be >= 0, got {value!r}")
        return value

    @field_validator("gain_db")
    @classmethod
    def _val_gain_db(cls, value: str | float | None) -> str | float | None:
        if value is not None:
            parse_db(value)
        return value

    @field_validator("loss_db")
    @classmethod
    def _val_loss_db(cls, value: str | float | None) -> str | float | None:
        if value is not None and parse_db(value) < 0.0:
            raise ValueError(f"loss_db must be >= 0 dB, got {value!r}")
        return value

    @field_validator("nf_db")
    @classmethod
    def _val_nf_db(cls, value: str | float | None) -> str | float | None:
        if value is not None and parse_db(value) < 0.0:
            raise ValueError(f"nf_db must be >= 0 dB, got {value!r}")
        return value

    @field_validator("iip3_dbm", "oip3_dbm", "ip1db_dbm", "op1db_dbm", "full_scale_dbm")
    @classmethod
    def _val_dbm(cls, value: str | float | None) -> str | float | None:
        if value is not None:
            _parse_dbm(value)
        return value

    @field_validator("temp_k")
    @classmethod
    def _val_temp(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError(f"temp_k must be finite, got {value!r}")
        return value

    @field_validator("n_bits")
    @classmethod
    def _val_nbits(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError(f"n_bits must be finite, got {value!r}")
        return value

    @model_validator(mode="after")
    def _check_exclusive_fields(self) -> StageSpec:
        if self.gain_db is not None and self.loss_db is not None:
            raise ValueError(
                f"Stage {self.name!r}: specify either 'gain_db' or 'loss_db', not both."
            )
        if self.jitter_s is not None and self.jitter is not None:
            raise ValueError(
                f"Stage {self.name!r}: specify either 'jitter_s' or 'jitter', not both."
            )
        if self.sparam_path is not None and self.rfpack_path is not None:
            raise ValueError(
                f"Stage {self.name!r}: specify either 'sparam_path' or 'rfpack_path', not both."
            )
        if (self.sparam_path is not None or self.rfpack_path is not None) and (
            self.in_port == self.out_port
        ):
            raise ValueError(
                f"Stage {self.name!r}: in_port and out_port must differ for measured 2-port stages."
            )
        return self


class RfLinkParams(BaseModel):
    """Optional free-space RF link budget parameters for FSPL & Shannon capacity."""

    model_config = ConfigDict(extra="forbid")

    freq: str | float
    distance: str | float
    tx_power_dbm: str | float
    tx_gain_dbi: str | float = 0.0
    rx_gain_dbi: str | float = 0.0
    misc_loss_db: str | float = 0.0
    target_data_rate_bps: float | None = Field(default=None, gt=0.0)

    @field_validator("freq")
    @classmethod
    def _val_freq(cls, value: str | float) -> str | float:
        if parse_frequency_hz(value) <= 0.0:
            raise ValueError(f"rf_link.freq must be > 0, got {value!r}")
        return value

    @field_validator("distance")
    @classmethod
    def _val_dist(cls, value: str | float) -> str | float:
        if parse_length_m(value) <= 0.0:
            raise ValueError(f"rf_link.distance must be > 0, got {value!r}")
        return value

    @field_validator("tx_power_dbm")
    @classmethod
    def _val_tx_p(cls, value: str | float) -> str | float:
        _parse_dbm(value)
        return value

    @field_validator("tx_gain_dbi", "rx_gain_dbi")
    @classmethod
    def _val_gain_dbi(cls, value: str | float) -> str | float:
        _parse_dbi(value)
        return value

    @field_validator("misc_loss_db")
    @classmethod
    def _val_misc(cls, value: str | float) -> str | float:
        if parse_db(value) < 0.0:
            raise ValueError(f"rf_link.misc_loss_db must be >= 0 dB, got {value!r}")
        return value


class ChainTargets(BaseModel):
    """System-level performance targets checked against the cascaded RF chain."""

    model_config = ConfigDict(extra="forbid")

    max_nf_db: str | float | None = None
    min_gain_db: str | float | None = None
    min_iip3_dbm: str | float | None = None
    min_sfdr_db: str | float | None = None
    min_ip1db_dbm: str | float | None = None
    max_mds_dbm: str | float | None = None
    max_evm_pct: str | float | None = None
    min_snr_db: str | float | None = None
    min_adc_headroom_db: str | float | None = None
    max_input_power_dbm: str | float | None = None
    rms_phase_noise_deg: str | float | None = None

    @field_validator("max_nf_db", "min_gain_db", "min_sfdr_db", "min_snr_db", "min_adc_headroom_db")
    @classmethod
    def _val_db(cls, value: str | float | None) -> str | float | None:
        if value is not None:
            parse_db(value)
        return value

    @field_validator("min_iip3_dbm", "min_ip1db_dbm", "max_mds_dbm", "max_input_power_dbm")
    @classmethod
    def _val_dbm(cls, value: str | float | None) -> str | float | None:
        if value is not None:
            _parse_dbm(value)
        return value

    @field_validator("max_evm_pct")
    @classmethod
    def _val_evm(cls, value: str | float | None) -> str | float | None:
        if value is not None and _parse_pct(value) <= 0.0:
            raise ValueError(f"max_evm_pct must be > 0, got {value!r}")
        return value

    @field_validator("rms_phase_noise_deg")
    @classmethod
    def _val_pn(cls, value: str | float | None) -> str | float | None:
        if value is not None and _parse_deg(value) < 0.0:
            raise ValueError(f"rms_phase_noise_deg must be >= 0, got {value!r}")
        return value


class LinkBudgetSpec(BaseModel):
    """Top-level declarative specification for a cascaded RF link budget."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1"] = "0.1"
    name: str = Field(min_length=1)
    description: str | None = None
    bandwidth: str | float | None = None
    freq: str | float | None = None
    band: tuple[str | float, str | float] | None = None
    temp_k: float = Field(default=IEEE_T0_K, gt=0.0)
    input_power_dbm: str | float | None = None
    rf_link: RfLinkParams | None = None
    stages: list[StageSpec] = Field(min_length=1)
    targets: ChainTargets = Field(default_factory=ChainTargets)

    @field_validator("bandwidth")
    @classmethod
    def _val_bw(cls, value: str | float | None) -> str | float | None:
        if value is not None and parse_frequency_hz(value) <= 0.0:
            raise ValueError(f"bandwidth must be > 0, got {value!r}")
        return value

    @field_validator("freq")
    @classmethod
    def _val_freq(cls, value: str | float | None) -> str | float | None:
        if value is not None and parse_frequency_hz(value) <= 0.0:
            raise ValueError(f"freq must be > 0, got {value!r}")
        return value

    @field_validator("band")
    @classmethod
    def _val_band(
        cls, value: tuple[str | float, str | float] | None
    ) -> tuple[str | float, str | float] | None:
        if value is not None:
            parse_band_hz(value)
        return value

    @field_validator("input_power_dbm")
    @classmethod
    def _val_pin(cls, value: str | float | None) -> str | float | None:
        if value is not None:
            _parse_dbm(value)
        return value

    @field_validator("temp_k")
    @classmethod
    def _val_temp(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"temp_k must be finite, got {value!r}")
        return value

    @model_validator(mode="after")
    def _val_unique_stage_names(self) -> LinkBudgetSpec:
        seen: set[str] = set()
        for st in self.stages:
            if st.name in seen:
                raise ValueError(f"Duplicate stage name in link budget: {st.name!r}")
            seen.add(st.name)
        return self


class StageBudgetRow(BaseModel):
    """Computed per-stage cascade metrics and attribution."""

    model_config = ConfigDict(extra="forbid")

    index: int
    name: str
    kind: StageKind
    temp_k: float
    gain_db: float | None = None
    nf_db: float | None = None
    iip3_dbm: float | None = None
    ip1db_dbm: float | None = None
    cum_gain_db: float | None = None
    cum_nf_db: float | None = None
    cum_iip3_dbm: float | None = None
    cum_ip1db_dbm: float | None = None
    noise_contrib_frac: float | None = None
    excess_noise_contrib_frac: float | None = None
    distortion_contrib_frac: float | None = None
    d_nf_sys_db_per_db_nf: float | None = None
    d_iip3_sys_db_per_db_iip3: float | None = None
    d_iip3_sys_db_per_db_gain: float | None = None
    iip3_source: str | None = None
    nf_source: str | None = None
    adc_snr_db: float | None = None
    adc_enob: float | None = None
    adc_eq_nf_db: float | None = None
    adc_headroom_db: float | None = None
    source_kind: Literal["scalar", "touchstone", "rfpack"] = "scalar"
    source_sha256: str | None = None
    eval_freq_hz: float | None = None
    vswr_in: float | None = None
    mismatch_loss_db: float | None = None
    available_gain_db: float | None = None
    gamma_in_mag: float | None = None
    gamma_out_mag: float | None = None
    noise_model: (
        Literal["scalar", "passive_thermal", "ieee_noise_data", "adc_equivalent_nf", "out_of_scope"]
        | None
    ) = None
    assumptions_checked: list[str] = Field(default_factory=list)


class LinkBudgetResult(BaseModel):
    """Complete deterministic output of a cascaded RF link budget evaluation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "0.1"
    name: str
    description: str | None = None
    overall_status: CheckStatus
    exit_code: int
    has_hard_violation: bool = False
    temp_k: float
    bandwidth_hz: float | None = None
    center_freq_hz: float | None = None
    band_hz: tuple[float, float] | None = None
    total_gain_db: float | None = None
    total_nf_db: float | None = None
    total_iip3_dbm: float | None = None
    coherent_iip3_dbm: float | None = None
    total_ip1db_dbm: float | None = None
    noise_floor_dbm: float | None = None
    sfdr_db: float | None = None
    mds_dbm: float | None = None
    rx_power_dbm: float | None = None
    fspl_db: float | None = None
    snr_db: float | None = None
    shannon_capacity_bps: float | None = None
    evm_floor_pct: float | None = None
    adc_enob: float | None = None
    adc_snr_db: float | None = None
    adc_eq_nf_db: float | None = None
    adc_headroom_db: float | None = None
    nf_bottleneck_stage: str | None = None
    linearity_bottleneck_stage: str | None = None
    bottleneck_stage: str | None = None
    assumptions_checked: list[str] = Field(default_factory=list)
    stages: list[StageBudgetRow] = Field(default_factory=list)
    results: list[CheckResult] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class LinkBudgetLoadError(ValueError):
    """Raised when a link budget YAML/dict cannot be parsed or fails schema validation."""


DEMO_5P8GHZ_RX_BUDGET: dict[str, Any] = {
    "schema_version": "0.1",
    "name": "5.8 GHz ISM Receiver Chain",
    "description": (
        "Reference 7-stage RX cascade (Antenna -> BPF -> LNA -> Mixer -> IF -> ATT -> ADC)."
    ),
    "band": ["5.725 GHz", "5.875 GHz"],
    "bandwidth": "20 MHz",
    "temp_k": 290.0,
    "input_power_dbm": -65.0,
    "stages": [
        {"name": "Antenna", "kind": "antenna", "gain_db": 2.0, "temp_k": 290.0},
        {"name": "BPF", "kind": "filter", "loss_db": 1.8, "temp_k": 290.0},
        {
            "name": "LNA",
            "kind": "lna",
            "gain_db": 18.0,
            "nf_db": 1.1,
            "iip3_dbm": 2.0,
            "ip1db_dbm": -7.6,
            "memoryless_cubic_compressive": True,
        },
        {
            "name": "Mixer",
            "kind": "mixer",
            "loss_db": 6.5,
            "nf_db": 7.5,
            "iip3_dbm": 12.0,
            "ip1db_dbm": 2.5,
        },
        {
            "name": "IF Amp",
            "kind": "lna",
            "gain_db": 32.0,
            "nf_db": 3.5,
            "oip3_dbm": 42.0,
            "op1db_dbm": 32.4,
            "memoryless_cubic_compressive": True,
        },
        {"name": "Pad", "kind": "attenuator", "loss_db": 3.0, "temp_k": 290.0},
        {
            "name": "ADC",
            "kind": "adc",
            "gain_db": 0.0,
            "n_bits": 14,
            "jitter": "150 fs",
            "full_scale_dbm": 10.0,
            "f_in": "200 MHz",
            "iip3_dbm": 28.0,
        },
    ],
    "targets": {
        "max_nf_db": 5.0,
        "min_gain_db": 35.0,
        "min_iip3_dbm": -19.0,
        "min_sfdr_db": 54.0,
        "min_adc_headroom_db": 10.0,
        "max_evm_pct": 5.0,
        "rms_phase_noise_deg": 1.0,
    },
}


def load_budget_from_text(text: str, *, source_name: str = "inline_budget.yaml") -> LinkBudgetSpec:
    """Parse and strictly validate a YAML link budget document."""
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise LinkBudgetLoadError(f"{source_name}: invalid YAML syntax: {exc}") from exc
    if not isinstance(raw, dict):
        raise LinkBudgetLoadError(f"{source_name}: expected top-level YAML mapping.")
    try:
        return LinkBudgetSpec.model_validate(raw)
    except ValidationError as exc:
        raise LinkBudgetLoadError(f"{source_name}: schema validation failed: {exc}") from exc


def load_budget_file(path: str | Path) -> LinkBudgetSpec:
    """Read and validate a link budget YAML file from disk."""
    p = Path(path)
    try:
        text = read_text_auto(p)
    except (OSError, UnicodeDecodeError) as exc:
        raise LinkBudgetLoadError(f"{p}: unable to read file: {exc}") from exc
    return load_budget_from_text(text, source_name=str(p))


def _resolve_stage_gain_db(st: StageSpec) -> float | None:
    if st.gain_db is not None:
        return parse_db(st.gain_db)
    if st.loss_db is not None:
        return -parse_db(st.loss_db)
    if st.kind in PASSIVE_STAGE_KINDS or st.kind == "adc":
        return 0.0
    return None


def _compute_exit_code_and_status(results: list[CheckResult]) -> tuple[CheckStatus, int, bool]:
    has_err = any(r.status == CheckStatus.ERROR for r in results)
    has_hard = any(
        r.status == CheckStatus.FAIL and r.tier == VerdictTier.HARD_VIOLATION for r in results
    )
    has_fail = any(r.status == CheckStatus.FAIL for r in results)
    has_warn = any(r.status == CheckStatus.WARN for r in results)
    has_pass = any(r.status == CheckStatus.PASS for r in results)
    if has_err:
        return CheckStatus.ERROR, 3, has_hard
    if has_hard:
        return CheckStatus.FAIL, 2, True
    if has_fail:
        return CheckStatus.FAIL, 1, False
    if has_warn:
        return CheckStatus.WARN, 0, False
    if has_pass:
        return CheckStatus.PASS, 0, False
    return CheckStatus.OUT_OF_SCOPE, 0, False


def _oos_check(rule_id: str, tier: VerdictTier, reason: str, provenance: str) -> CheckResult:
    return CheckResult(
        rule_id=rule_id,
        category="link_budget",
        tier=tier,
        status=CheckStatus.OUT_OF_SCOPE,
        provenance=provenance,
        message=f"Abstained: {reason}",
    )


def _interp_complex(
    freqs: Any, vals: Any, target_hz: float
) -> complex:
    re = float(np.interp(target_hz, freqs, np.real(vals)))
    im = float(np.interp(target_hz, freqs, np.imag(vals)))
    return complex(re, im)


def _load_measured_stage(
    st: StageSpec,
    anchor_dir: Path,
    default_freq_hz: float | None,
) -> dict[str, Any]:
    """Read-only load of a measured .sNp or .rfpack.zip stage evaluated at eval_freq."""
    is_rfpack = st.rfpack_path is not None
    raw_path = st.rfpack_path if is_rfpack else st.sparam_path
    assert raw_path is not None
    p = Path(raw_path)
    resolved = p.resolve() if p.is_absolute() else (anchor_dir / p).resolve()
    if not resolved.is_file():
        raise LinkBudgetLoadError(f"Stage {st.name!r}: artifact not found: {resolved}")

    if is_rfpack:
        try:
            bundle = load_rfpack(resolved)
        except (ValueError, OSError, json.JSONDecodeError) as exc:
            raise LinkBudgetLoadError(f"Stage {st.name!r}: invalid .rfpack.zip: {exc}") from exc
        ts_sha = str(bundle["touchstone_sha256"])
        suffix = Path(str(bundle["touchstone_name"])).suffix or ".s2p"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(bundle["touchstone_bytes"])
            tmp_ts = Path(tf.name)
        try:
            net = load_touchstone(tmp_ts)
        except TouchstoneLoadError as exc:
            raise LinkBudgetLoadError(
                f"Stage {st.name!r}: embedded Touchstone invalid: {exc}"
            ) from exc
        finally:
            tmp_ts.unlink(missing_ok=True)
        source_kind: Literal["touchstone", "rfpack"] = "rfpack"
    else:
        ts_bytes = resolved.read_bytes()
        ts_sha = hashlib.sha256(ts_bytes).hexdigest()
        try:
            net = load_touchstone(resolved)
        except TouchstoneLoadError as exc:
            raise LinkBudgetLoadError(
                f"Stage {st.name!r}: unable to load Touchstone {resolved}: {exc}"
            ) from exc
        source_kind = "touchstone"

    if not net.is_finite:
        raise LinkBudgetLoadError(
            f"Stage {st.name!r}: measured S-parameters contain NaN or Inf."
        )
    if st.in_port > net.n_ports or st.out_port > net.n_ports:
        raise LinkBudgetLoadError(
            f"Stage {st.name!r}: port indices ({st.in_port}, {st.out_port}) exceed "
            f"network port count ({net.n_ports})."
        )

    f_hz = parse_frequency_hz(st.eval_freq) if st.eval_freq is not None else default_freq_hz
    if f_hz is None:
        raise LinkBudgetLoadError(
            f"Stage {st.name!r}: measured stage requires eval_freq or top-level freq/band."
        )
    f_lo = float(net.freq_hz[0])
    f_hi = float(net.freq_hz[-1])
    if f_hz < f_lo - 1e-6 or f_hz > f_hi + 1e-6:
        raise LinkBudgetLoadError(
            f"Stage {st.name!r}: eval_freq {f_hz / 1e9:.4g} GHz is outside sweep "
            f"[{f_lo / 1e9:.4g}, {f_hi / 1e9:.4g}] GHz (extrapolation forbidden)."
        )

    raw_noise = net.noise
    try:
        renorm = renormalize_network(net, z_ref=50.0)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise LinkBudgetLoadError(
            f"Stage {st.name!r}: 50 Ohm power-wave renormalization failed: {exc}"
        ) from exc

    i_p = st.in_port - 1
    o_p = st.out_port - 1
    s11 = _interp_complex(renorm.freq_hz, renorm.s[:, i_p, i_p], f_hz)
    s12 = _interp_complex(renorm.freq_hz, renorm.s[:, i_p, o_p], f_hz)
    s21 = _interp_complex(renorm.freq_hz, renorm.s[:, o_p, i_p], f_hz)
    s22 = _interp_complex(renorm.freq_hz, renorm.s[:, o_p, o_p], f_hz)

    # Touchstone [Noise Data] is strictly defined for 2-port pair (in_port=1, out_port=2).
    noise_pt: dict[str, Any] | None = None
    if raw_noise is not None and (st.in_port, st.out_port) == (1, 2):
        nf_lo = float(raw_noise.freq_hz[0])
        nf_hi = float(raw_noise.freq_hz[-1])
        if nf_lo - 1e-6 <= f_hz <= nf_hi + 1e-6:
            nfmin_db = float(np.interp(f_hz, raw_noise.freq_hz, raw_noise.nfmin_db))
            g_opt = _interp_complex(raw_noise.freq_hz, raw_noise.gamma_opt, f_hz)
            rn_ohm = float(np.interp(f_hz, raw_noise.freq_hz, raw_noise.rn_ohm))
            if (
                math.isfinite(nfmin_db)
                and math.isfinite(rn_ohm)
                and math.isfinite(g_opt.real)
                and math.isfinite(g_opt.imag)
                and rn_ohm >= 0.0
                and abs(g_opt) < 1.0
            ):
                noise_pt = {
                    "nfmin_db": nfmin_db,
                    "gamma_opt": g_opt,
                    "rn_ohm": rn_ohm,
                    "z0_ohm": float(raw_noise.z0_ohm),
                }

    return {
        "source_kind": source_kind,
        "source_sha256": ts_sha,
        "eval_freq_hz": float(f_hz),
        "s11": s11,
        "s12": s12,
        "s21": s21,
        "s22": s22,
        "noise": noise_pt,
    }


def _ieee_noise_factor(
    noise_pt: dict[str, Any], gamma_s: complex, z_ref: float = 50.0
) -> float | None:
    """IEEE noise factor F(Gamma_S) transformed into the z_ref (50 Ohm) reference frame."""
    gs_mag2 = abs(gamma_s) ** 2
    if gs_mag2 >= 1.0 - 1e-12:
        return None
    f_min = db_to_linear_power(float(noise_pt["nfmin_db"]))
    g_opt_src = complex(noise_pt["gamma_opt"])
    z0_src = float(noise_pt["z0_ohm"])
    if z0_src <= 0.0 or not math.isfinite(z0_src):
        return None
    if abs(z0_src - z_ref) > 1e-9:
        denom_z = 1.0 - g_opt_src
        if abs(denom_z) <= 1e-15:
            return None
        z_opt = z0_src * (1.0 + g_opt_src) / denom_z
        g_opt = (z_opt - z_ref) / (z_opt + z_ref)
    else:
        g_opt = g_opt_src
    denom = (1.0 - gs_mag2) * (abs(1.0 + g_opt) ** 2)
    if denom <= 1e-15:
        return None
    rn_norm = float(noise_pt["rn_ohm"]) / z_ref
    f_val = f_min + 4.0 * rn_norm * (abs(gamma_s - g_opt) ** 2) / denom
    if not math.isfinite(f_val) or f_val <= 0.0:
        return None
    return float(f_val)


def _propagate_budget_gammas(
    stages: list[StageSpec],
    measured_data: list[dict[str, Any] | None],
) -> tuple[list[complex], list[complex | None], list[complex | None]]:
    """Propagate forward Gamma_S/Gamma_out and backward Gamma_in across measured 2-port stages."""
    gamma_s_list: list[complex] = []
    gamma_out_list: list[complex | None] = []
    g_s_cur: complex = 0.0 + 0.0j
    for idx_m, (st_m, md) in enumerate(zip(stages, measured_data, strict=True)):
        if md is None:
            gamma_s_list.append(0.0 + 0.0j)
            gamma_out_list.append(None)
            g_s_cur = 0.0 + 0.0j
            continue
        prev_was_scalar = idx_m == 0 or measured_data[idx_m - 1] is None
        if prev_was_scalar and abs(st_m.z_source_ohm - 50.0) > 1e-9:
            g_s_cur = complex((st_m.z_source_ohm - 50.0) / (st_m.z_source_ohm + 50.0), 0.0)
        gamma_s_list.append(g_s_cur)
        denom_s = 1.0 - md["s11"] * g_s_cur
        g_out = (
            md["s22"] + (md["s12"] * md["s21"] * g_s_cur) / denom_s
            if abs(denom_s) > 1e-15
            else None
        )
        gamma_out_list.append(g_out)
        g_s_cur = g_out if (g_out is not None and math.isfinite(abs(g_out))) else 0.0 + 0.0j

    gamma_in_list: list[complex | None] = [None] * len(stages)
    g_l_cur: complex = 0.0 + 0.0j
    for idx_m in range(len(stages) - 1, -1, -1):
        md = measured_data[idx_m]
        if md is None:
            g_l_cur = 0.0 + 0.0j
            continue
        denom_l = 1.0 - md["s22"] * g_l_cur
        g_in = (
            md["s11"] + (md["s12"] * md["s21"] * g_l_cur) / denom_l
            if abs(denom_l) > 1e-15
            else None
        )
        gamma_in_list[idx_m] = g_in
        g_l_cur = g_in if (g_in is not None and math.isfinite(abs(g_in))) else 0.0 + 0.0j
    return gamma_s_list, gamma_out_list, gamma_in_list


def _evaluate_measured_stage(
    st: StageSpec,
    md: dict[str, Any],
    g_s_k: complex,
    g_out_k: complex | None,
    g_in_k: complex | None,
    source_kind: str,
    eval_freq_hz: float | None,
    st_assumptions: list[str],
    pre_checks: list[CheckResult],
) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
    """Compute VSWR, mismatch loss, available gain G_a, and enforce passive passivity gate."""
    vswr_in: float | None = None
    mismatch_loss_db: float | None = None
    available_gain_db: float | None = None
    gamma_in_mag: float | None = None
    gamma_out_mag: float | None = None
    g_a_lin: float | None = None

    if g_in_k is not None and math.isfinite(abs(g_in_k)):
        gamma_in_mag = abs(g_in_k)
        if gamma_in_mag < 1.0 - 1e-12:
            vswr_in = (1.0 + gamma_in_mag) / (1.0 - gamma_in_mag)
            if 1e-12 < abs(g_s_k) < 1.0 - 1e-12:
                mm_num = (1.0 - abs(g_s_k) ** 2) * (1.0 - gamma_in_mag**2)
                mm_den = abs(1.0 - g_s_k * g_in_k) ** 2
                mismatch_loss_db = -10.0 * math.log10(max(mm_num / max(mm_den, 1e-30), 1e-30))
            else:
                mismatch_loss_db = -10.0 * math.log10(max(1.0 - gamma_in_mag**2, 1e-30))
    if g_out_k is not None and math.isfinite(abs(g_out_k)):
        gamma_out_mag = abs(g_out_k)
    denom_s = 1.0 - md["s11"] * g_s_k
    if (
        g_out_k is not None
        and gamma_out_mag is not None
        and abs(g_s_k) < 1.0 - 1e-12
        and gamma_out_mag < 1.0 - 1e-12
        and abs(denom_s) > 1e-15
    ):
        num_ga = (abs(md["s21"]) ** 2) * (1.0 - abs(g_s_k) ** 2)
        den_ga = (abs(denom_s) ** 2) * (1.0 - gamma_out_mag**2)
        if num_ga > 0.0 and den_ga > 0.0:
            g_a_lin = num_ga / den_ga
            available_gain_db = linear_power_to_db(g_a_lin)
    st_assumptions.append(
        f"measured 2-port ({source_kind}, ports {st.in_port}->{st.out_port}) "
        f"@ {eval_freq_hz / 1e9:.4g} GHz (50 Ohm power-wave renorm)"
        if eval_freq_hz is not None
        else f"measured 2-port ({source_kind})"
    )
    if st.kind in PASSIVE_STAGE_KINDS and (
        (g_a_lin is not None and g_a_lin > 1.0 + 1e-6)
        or (gamma_in_mag is not None and gamma_in_mag >= 1.0 + 1e-6)
        or (gamma_out_mag is not None and gamma_out_mag >= 1.0 + 1e-6)
    ):
        is_gain_violation = g_a_lin is not None and g_a_lin > 1.0 + 1e-6
        meas_val = (
            available_gain_db
            if (is_gain_violation and available_gain_db is not None)
            else max(gamma_in_mag or 0.0, gamma_out_mag or 0.0)
        )
        ga_s = f"{available_gain_db:.4f} dB" if available_gain_db is not None else "N/A"
        gi_s = f"{gamma_in_mag:.5f}" if gamma_in_mag is not None else "N/A"
        go_s = f"{gamma_out_mag:.5f}" if gamma_out_mag is not None else "N/A"
        pre_checks.append(
            CheckResult(
                rule_id=f"budget.passivity.{_slugify(st.name)}",
                category="link_budget",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                measured=round(meas_val, 6),
                limit=0.0 if is_gain_violation else 1.0,
                margin=round(
                    (0.0 - meas_val) if is_gain_violation else (1.0 - meas_val), 6
                ),
                units="dB" if is_gain_violation else "|Gamma|",
                worst_freq_hz=eval_freq_hz,
                provenance="conservation_of_energy (no silent passivity enforcement)",
                message=(
                    f"Passive measured stage '{st.name}' violates passivity "
                    f"(G_a={ga_s}, |Gamma_in|={gi_s}, |Gamma_out|={go_s})."
                ),
                remediation_hint=(
                    "Re-export clean passive Touchstone data; do NOT silently clamp gain."
                ),
            )
        )
    return vswr_in, mismatch_loss_db, available_gain_db, gamma_in_mag, gamma_out_mag, g_a_lin


def _evaluate_adc_stage(
    st: StageSpec,
    center_freq_hz: float | None,
    bw_hz: float | None,
    p_in_ref_dbm: float | None,
    gain_complete: bool,
    cum_g_before_db: float,
    st_assumptions: list[str],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute ADC (enob, snr_db, eq_nf_db, headroom_db)."""
    adc_snr_db: float | None = None
    adc_enob: float | None = None
    adc_eq_nf_db: float | None = None
    adc_headroom_db: float | None = None
    if st.n_bits is not None:
        f_in_hz = _resolve_center_freq_hz(st.f_in, st.band) or center_freq_hz
        if f_in_hz is not None:
            jit_s = (
                st.jitter_s
                if st.jitter_s is not None
                else (parse_time_s(st.jitter) if st.jitter is not None else 0.0)
            )
            if st.jitter_s is None and st.jitter is None:
                st_assumptions.append("adc_jitter_s = 0.0 s (ideal clock)")
            _snr_q, _snr_j, enob = compute_adc_enob_ceiling(st.n_bits, f_in_hz, jit_s)
            adc_enob = enob
            adc_snr_db = 6.0206 * enob + 1.7609
            st_assumptions.append(
                f"adc_enob = {enob:.2f} bits @ f_in={f_in_hz / 1e6:g} MHz, "
                f"jitter={jit_s * 1e15:.1f} fs"
            )
    if st.full_scale_dbm is not None:
        fs_dbm = _parse_dbm(st.full_scale_dbm)
        if adc_snr_db is not None and bw_hz is not None:
            proc_gain_db = 0.0
            if st.f_s is not None:
                fs_hz = parse_frequency_hz(st.f_s)
                if fs_hz > 2.0 * bw_hz:
                    proc_gain_db = 10.0 * math.log10((0.5 * fs_hz) / bw_hz)
            p_noise_adc_dbm = fs_dbm - adc_snr_db - proc_gain_db
            ktb_dbm = compute_mds_sensitivity_dbm(bw_hz, 0.0, 0.0, temp_k=IEEE_T0_K)
            adc_eq_nf_db = linear_power_to_db(
                1.0 + db_to_linear_power(p_noise_adc_dbm - ktb_dbm)
            )
            st_assumptions.append(
                "adc_equivalent_nf = 10log10(1 + P_noise_adc / kT0B) (T0=290 K"
                + (f", PG={proc_gain_db:.2f} dB" if proc_gain_db > 0.0 else "")
                + ")"
            )
        if p_in_ref_dbm is not None and gain_complete:
            adc_headroom_db = fs_dbm - (p_in_ref_dbm + cum_g_before_db)
    return adc_enob, adc_snr_db, adc_eq_nf_db, adc_headroom_db


def _compute_budget_attributions(
    rows: list[StageBudgetRow],
    *,
    nf_complete: bool,
    gain_complete: bool,
    iip3_complete: bool,
    delta_f_terms: list[float],
    excess_f_terms: list[float],
    g_lin_noise_before_list: list[float],
    f_linear_list: list[float | None],
    inv_iip3_terms: list[float | None],
) -> tuple[str | None, str | None]:
    """Populate per-stage NF & IIP3 contribution fractions and return bottleneck names."""
    nf_bottleneck_stage: str | None = None
    if nf_complete and gain_complete and delta_f_terms:
        f_tot_sum = sum(delta_f_terms)
        exc_sum = sum(excess_f_terms)
        best_exc = 0.0
        for row, df_val, ef_val, g_prev, f_k in zip(
            rows, delta_f_terms, excess_f_terms, g_lin_noise_before_list, f_linear_list, strict=True
        ):
            row.noise_contrib_frac = round(df_val / f_tot_sum, 6) if f_tot_sum > 0.0 else None
            row.excess_noise_contrib_frac = round(ef_val / exc_sum, 6) if exc_sum > 0.0 else 0.0
            row.d_nf_sys_db_per_db_nf = (
                round(f_k / (g_prev * f_tot_sum), 12)
                if (f_k is not None and g_prev > 0.0 and f_tot_sum > 0.0)
                else 0.0
            )
            if ef_val > best_exc:
                best_exc = ef_val
                nf_bottleneck_stage = row.name

    linearity_bottleneck_stage: str | None = None
    if iip3_complete and gain_complete:
        inv_sum = sum(t for t in inv_iip3_terms if t is not None)
        best_inv = 0.0
        if inv_sum > 0.0:
            inv_vals = [t if t is not None else 0.0 for t in inv_iip3_terms]
            n_stages = len(rows)
            for idx_s, (row, inv_t) in enumerate(zip(rows, inv_iip3_terms, strict=True)):
                if inv_t is None:
                    continue
                row.distortion_contrib_frac = round(inv_t / inv_sum, 6)
                row.d_iip3_sys_db_per_db_iip3 = round(inv_t / inv_sum, 10)
                downstream_sum = sum(inv_vals[idx_s + 1 :]) if idx_s + 1 < n_stages else 0.0
                row.d_iip3_sys_db_per_db_gain = (
                    round(-downstream_sum / inv_sum, 10) if downstream_sum > 0.0 else 0.0
                )
                if inv_t > best_inv:
                    best_inv = inv_t
                    linearity_bottleneck_stage = row.name
    return nf_bottleneck_stage, linearity_bottleneck_stage


def _compute_chain_link_and_evm(
    spec: LinkBudgetSpec,
    *,
    bw_hz: float | None,
    total_nf_db: float | None,
    total_iip3_dbm: float | None,
    chain_assumptions: list[str],
) -> dict[str, float | None]:
    """Compute chain-level noise floor, MDS, SFDR, FSPL, RX power, SNR, Shannon & EVM floor."""
    noise_floor_dbm: float | None = None
    sfdr_db: float | None = None
    mds_dbm: float | None = None
    fspl_db: float | None = None
    rx_power_dbm: float | None = None
    snr_db: float | None = None
    shannon_bps: float | None = None
    evm_floor_pct: float | None = None

    if bw_hz is not None and total_nf_db is not None:
        noise_floor_dbm = round(
            compute_mds_sensitivity_dbm(bw_hz, total_nf_db, 0.0, temp_k=spec.temp_k), 4
        )
        req_snr_for_mds = parse_db(spec.targets.min_snr_db) if spec.targets.min_snr_db else 0.0
        mds_dbm = round(
            compute_mds_sensitivity_dbm(bw_hz, total_nf_db, req_snr_for_mds, temp_k=spec.temp_k), 4
        )
        if spec.targets.min_snr_db is None and spec.targets.max_mds_dbm is not None:
            chain_assumptions.append("mds_snr_min_db = 0.0 dB (unity SNR noise-floor sensitivity)")
        if total_iip3_dbm is not None:
            sfdr_db = round(compute_sfdr_db(total_iip3_dbm, noise_floor_dbm), 4)

    if spec.rf_link is not None:
        link_f_hz = parse_frequency_hz(spec.rf_link.freq)
        dist_m = parse_length_m(spec.rf_link.distance)
        fspl_db = round(compute_fspl_db(link_f_hz, dist_m), 4)
        eirp_dbm = _parse_dbm(spec.rf_link.tx_power_dbm) + _parse_dbi(spec.rf_link.tx_gain_dbi)
        rx_ant_gain_dbi = _parse_dbi(spec.rf_link.rx_gain_dbi)
        has_ant_stage = any(
            s.kind == "antenna" and (s.gain_db is not None and parse_db(s.gain_db) > 0.0)
            for s in spec.stages
        )
        if has_ant_stage and abs(rx_ant_gain_dbi) > 1e-6:
            chain_assumptions.append(
                "warning: rf_link.rx_gain_dbi is non-zero alongside a positive-gain antenna "
                "stage; check to avoid double-counting antenna gain."
            )
        rx_power_dbm = round(
            eirp_dbm
            + rx_ant_gain_dbi
            - fspl_db
            - parse_db(spec.rf_link.misc_loss_db),
            4,
        )
        chain_assumptions.append("free_space_los == True (rf_link FSPL)")
        if noise_floor_dbm is not None:
            snr_db = round(rx_power_dbm - noise_floor_dbm, 4)
            if bw_hz is not None:
                shannon_bps = compute_shannon_capacity_bps(bw_hz, snr_db)
    elif spec.input_power_dbm is not None:
        rx_power_dbm = round(_parse_dbm(spec.input_power_dbm), 4)
        if noise_floor_dbm is not None:
            snr_db = round(rx_power_dbm - noise_floor_dbm, 4)
            if bw_hz is not None:
                shannon_bps = compute_shannon_capacity_bps(bw_hz, snr_db)

    if snr_db is not None:
        pn_deg = (
            _parse_deg(spec.targets.rms_phase_noise_deg)
            if spec.targets.rms_phase_noise_deg is not None
            else 0.0
        )
        evm_floor_pct = round(compute_evm_floor_pct(snr_db, rms_phase_noise_deg=pn_deg), 4)

    return {
        "noise_floor_dbm": noise_floor_dbm,
        "sfdr_db": sfdr_db,
        "mds_dbm": mds_dbm,
        "fspl_db": fspl_db,
        "rx_power_dbm": rx_power_dbm,
        "snr_db": snr_db,
        "shannon_bps": shannon_bps,
        "evm_floor_pct": evm_floor_pct,
    }


def _build_budget_target_checks(
    spec: LinkBudgetSpec,
    pre_checks: list[CheckResult],
    *,
    total_gain_db: float | None,
    total_nf_db: float | None,
    total_iip3_dbm: float | None,
    coherent_iip3_dbm: float | None,
    total_ip1db_dbm: float | None,
    chain: dict[str, float | None],
    adc_headroom_last: float | None,
    nf_bottleneck_stage: str | None,
    linearity_bottleneck_stage: str | None,
    missing_nf_stages: list[str],
    missing_iip3_stages: list[str],
    missing_gain_stages: list[str],
) -> list[CheckResult]:
    """Assemble all link-budget target CheckResult assertions with honest OUT_OF_SCOPE guards."""
    checks: list[CheckResult] = list(pre_checks)
    t = spec.targets
    noise_floor_dbm = chain["noise_floor_dbm"]
    sfdr_db = chain["sfdr_db"]
    mds_dbm = chain["mds_dbm"]
    rx_power_dbm = chain["rx_power_dbm"]
    snr_db = chain["snr_db"]
    shannon_bps = chain["shannon_bps"]
    evm_floor_pct = chain["evm_floor_pct"]

    if t.max_nf_db is not None:
        lim = parse_db(t.max_nf_db)
        if total_nf_db is None:
            missing = ", ".join(missing_nf_stages + missing_gain_stages) or "stage parameters"
            checks.append(
                _oos_check(
                    "budget.max_nf_db",
                    VerdictTier.CONDITIONAL_BOUND,
                    f"Missing NF or gain on active stage(s): {missing}.",
                    "bounds.friis_noise",
                )
            )
        else:
            tier = VerdictTier.HARD_VIOLATION if lim < 0.0 else VerdictTier.CONDITIONAL_BOUND
            margin = lim - total_nf_db
            passed = margin >= 0.0
            checks.append(
                CheckResult(
                    rule_id="budget.max_nf_db",
                    category="link_budget",
                    tier=tier,
                    status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                    measured=total_nf_db,
                    limit=lim,
                    margin=round(margin, 4),
                    units="dB",
                    provenance="bounds.friis_noise",
                    message=f"Cascaded NF={total_nf_db:.2f} dB vs max {lim:.2f} dB.",
                    remediation_hint=(
                        None
                        if passed
                        else (
                            f"Reduce loss or NF at bottleneck stage '{nf_bottleneck_stage}' "
                            "or add low-noise pre-gain."
                        )
                    ),
                )
            )

    if t.min_gain_db is not None:
        lim = parse_db(t.min_gain_db)
        if total_gain_db is None:
            checks.append(
                _oos_check(
                    "budget.min_gain_db",
                    VerdictTier.SPEC_ASSERTION,
                    f"Missing gain_db/loss_db on stage(s): {', '.join(missing_gain_stages)}.",
                    "cascade_gain_sum",
                )
            )
        else:
            margin = total_gain_db - lim
            checks.append(
                CheckResult(
                    rule_id="budget.min_gain_db",
                    category="link_budget",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                    measured=total_gain_db,
                    limit=lim,
                    margin=round(margin, 4),
                    units="dB",
                    provenance="cascade_gain_sum",
                    message=f"Total chain gain={total_gain_db:.2f} dB vs min {lim:.2f} dB.",
                )
            )

    if t.min_iip3_dbm is not None:
        lim = _parse_dbm(t.min_iip3_dbm)
        if total_iip3_dbm is None:
            missing = ", ".join(missing_iip3_stages + missing_gain_stages) or "linearity specs"
            checks.append(
                _oos_check(
                    "budget.min_iip3_dbm",
                    VerdictTier.CONDITIONAL_BOUND,
                    f"Missing IIP3/OIP3 (or cubic flag + P1dB) on stage(s): {missing}.",
                    "bounds.iip3_sfdr_cascade",
                )
            )
        else:
            margin = total_iip3_dbm - lim
            passed = margin >= 0.0
            checks.append(
                CheckResult(
                    rule_id="budget.min_iip3_dbm",
                    category="link_budget",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                    measured=total_iip3_dbm,
                    limit=lim,
                    margin=round(margin, 4),
                    units="dBm",
                    provenance="bounds.iip3_sfdr_cascade",
                    message=f"Power-sum IIP3={total_iip3_dbm:.2f} dBm vs min {lim:.2f} dBm.",
                    remediation_hint=(
                        None
                        if passed
                        else (
                            f"Improve linearity or lower preceding gain before "
                            f"'{linearity_bottleneck_stage}'."
                        )
                    ),
                )
            )
            if passed and coherent_iip3_dbm is not None and coherent_iip3_dbm < lim:
                checks.append(
                    CheckResult(
                        rule_id="budget.coherent_iip3_warning",
                        category="link_budget",
                        tier=VerdictTier.MODEL_BENCHMARK,
                        status=CheckStatus.WARN,
                        measured=coherent_iip3_dbm,
                        limit=lim,
                        margin=round(coherent_iip3_dbm - lim, 4),
                        units="dBm",
                        provenance="bounds.iip3_sfdr_cascade (coherent voltage-sum worst case)",
                        message=(
                            f"Coherent voltage-sum IIP3={coherent_iip3_dbm:.2f} dBm "
                            f"falls below min {lim:.2f} dBm even though power-sum passes."
                        ),
                    )
                )

    if t.min_ip1db_dbm is not None:
        lim = _parse_dbm(t.min_ip1db_dbm)
        if total_ip1db_dbm is None:
            checks.append(
                _oos_check(
                    "budget.min_ip1db_dbm",
                    VerdictTier.CONDITIONAL_BOUND,
                    "Missing IP1dB/OP1dB (or memoryless_cubic_compressive + IIP3) "
                    "on active stages.",
                    "bounds.p1db_iip3_cubic_relation",
                )
            )
        else:
            margin = total_ip1db_dbm - lim
            checks.append(
                CheckResult(
                    rule_id="budget.min_ip1db_dbm",
                    category="link_budget",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                    measured=total_ip1db_dbm,
                    limit=lim,
                    margin=round(margin, 4),
                    units="dBm",
                    provenance="bounds.p1db_iip3_cubic_relation",
                    message=f"Cascaded IP1dB={total_ip1db_dbm:.2f} dBm vs min {lim:.2f} dBm.",
                )
            )

    if t.min_sfdr_db is not None:
        lim = parse_db(t.min_sfdr_db)
        if sfdr_db is None:
            checks.append(
                _oos_check(
                    "budget.min_sfdr_db",
                    VerdictTier.HARD_VIOLATION,
                    "Requires bandwidth plus complete NF and IIP3 across all active stages.",
                    "bounds.iip3_sfdr_cascade",
                )
            )
        else:
            margin = sfdr_db - lim
            passed = margin >= 0.0
            checks.append(
                CheckResult(
                    rule_id="budget.min_sfdr_db",
                    category="link_budget",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                    measured=sfdr_db,
                    limit=lim,
                    margin=round(margin, 4),
                    units="dB",
                    provenance="bounds.iip3_sfdr_cascade",
                    message=(
                        f"Cascaded SFDR={sfdr_db:.2f} dB vs min {lim:.2f} dB "
                        f"(IIP3={total_iip3_dbm:.2f} dBm, N={noise_floor_dbm:.2f} dBm)."
                    ),
                    remediation_hint=(
                        None
                        if passed
                        else "Lower NF, raise IIP3, or narrow channel bandwidth to raise SFDR."
                    ),
                )
            )

    if t.max_mds_dbm is not None:
        lim = _parse_dbm(t.max_mds_dbm)
        if mds_dbm is None:
            checks.append(
                _oos_check(
                    "budget.max_mds_dbm",
                    VerdictTier.HARD_VIOLATION,
                    "Requires bandwidth plus complete NF across all active stages.",
                    "bounds.thermal_mds_sensitivity",
                )
            )
        else:
            margin = lim - mds_dbm
            passed = margin >= 0.0
            checks.append(
                CheckResult(
                    rule_id="budget.max_mds_dbm",
                    category="link_budget",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                    measured=mds_dbm,
                    limit=lim,
                    margin=round(margin, 4),
                    units="dBm",
                    provenance="bounds.thermal_mds_sensitivity",
                    message=f"Thermal MDS floor={mds_dbm:.2f} dBm vs max {lim:.2f} dBm.",
                    remediation_hint=(
                        None
                        if passed
                        else (
                            f"Target sensitivity exceeds kTB+NF+SNR floor; reduce NF at "
                            f"'{nf_bottleneck_stage}' or narrow bandwidth."
                        )
                    ),
                )
            )

    if t.min_snr_db is not None:
        lim = parse_db(t.min_snr_db)
        if snr_db is None:
            checks.append(
                _oos_check(
                    "budget.min_snr_db",
                    VerdictTier.SPEC_ASSERTION,
                    "Requires input_power_dbm (or rf_link), bandwidth, and complete NF.",
                    "bounds.link_budget_shannon",
                )
            )
        else:
            margin = snr_db - lim
            checks.append(
                CheckResult(
                    rule_id="budget.min_snr_db",
                    category="link_budget",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                    measured=snr_db,
                    limit=lim,
                    margin=round(margin, 4),
                    units="dB",
                    provenance="bounds.link_budget_shannon",
                    message=f"Achievable SNR={snr_db:.2f} dB vs min {lim:.2f} dB.",
                )
            )

    if t.max_evm_pct is not None:
        lim = _parse_pct(t.max_evm_pct)
        if evm_floor_pct is None:
            checks.append(
                _oos_check(
                    "budget.max_evm_pct",
                    VerdictTier.HARD_VIOLATION,
                    "Requires achievable SNR (input_power_dbm or rf_link, bandwidth, NF).",
                    "bounds.evm_snr_phase_noise",
                )
            )
        else:
            margin = lim - evm_floor_pct
            passed = margin >= 0.0
            checks.append(
                CheckResult(
                    rule_id="budget.max_evm_pct",
                    category="link_budget",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.PASS if passed else CheckStatus.FAIL,
                    measured=evm_floor_pct,
                    limit=lim,
                    margin=round(margin, 4),
                    units="%",
                    provenance="bounds.evm_snr_phase_noise",
                    message=f"EVM floor={evm_floor_pct:.2f}% vs max {lim:.2f}%.",
                    remediation_hint=(
                        None
                        if passed
                        else "Increase link SNR, lower LO phase noise, or lower QAM order."
                    ),
                )
            )

    if t.min_adc_headroom_db is not None:
        lim = parse_db(t.min_adc_headroom_db)
        if adc_headroom_last is None:
            checks.append(
                _oos_check(
                    "budget.min_adc_headroom_db",
                    VerdictTier.SPEC_ASSERTION,
                    "Requires an adc stage with full_scale_dbm and "
                    "input_power_dbm/max_input_power_dbm.",
                    "bounds.thermal_noise_adc_enob",
                )
            )
        else:
            margin = adc_headroom_last - lim
            checks.append(
                CheckResult(
                    rule_id="budget.min_adc_headroom_db",
                    category="link_budget",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                    measured=round(adc_headroom_last, 4),
                    limit=lim,
                    margin=round(margin, 4),
                    units="dB",
                    provenance="bounds.thermal_noise_adc_enob",
                    message=(
                        f"ADC clipping headroom={adc_headroom_last:.2f} dB vs min {lim:.2f} dB."
                    ),
                )
            )

    if t.max_input_power_dbm is not None:
        lim = _parse_dbm(t.max_input_power_dbm)
        if rx_power_dbm is not None:
            margin = lim - rx_power_dbm
            checks.append(
                CheckResult(
                    rule_id="budget.max_input_power_dbm",
                    category="link_budget",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS if margin >= 0.0 else CheckStatus.FAIL,
                    measured=rx_power_dbm,
                    limit=lim,
                    margin=round(margin, 4),
                    units="dBm",
                    provenance="link_power_envelope",
                    message=f"Input power={rx_power_dbm:.2f} dBm vs max {lim:.2f} dBm.",
                )
            )
        else:
            checks.append(
                _oos_check(
                    "budget.max_input_power_dbm",
                    VerdictTier.SPEC_ASSERTION,
                    "No input_power_dbm or rf_link power specified to compare against limit.",
                    "link_power_envelope",
                )
            )

    if spec.rf_link is not None and spec.rf_link.target_data_rate_bps is not None:
        tgt_bps = spec.rf_link.target_data_rate_bps
        if shannon_bps is None:
            checks.append(
                _oos_check(
                    "budget.shannon_capacity",
                    VerdictTier.HARD_VIOLATION,
                    "Requires bandwidth and complete NF to evaluate Shannon capacity.",
                    "bounds.link_budget_shannon",
                )
            )
        else:
            margin_mbps = (shannon_bps - tgt_bps) / 1e6
            checks.append(
                CheckResult(
                    rule_id="budget.shannon_capacity",
                    category="link_budget",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.PASS if shannon_bps >= tgt_bps else CheckStatus.FAIL,
                    measured=round(tgt_bps / 1e6, 4),
                    limit=round(shannon_bps / 1e6, 4),
                    margin=round(margin_mbps, 4),
                    units="Mbps",
                    provenance="bounds.link_budget_shannon",
                    message=(
                        f"Target rate={tgt_bps / 1e6:.2f} Mbps vs Shannon ceiling "
                        f"{shannon_bps / 1e6:.2f} Mbps."
                    ),
                )
            )
    return checks


def evaluate_link_budget(
    spec: LinkBudgetSpec,
    *,
    base_dir: str | Path | None = None,
) -> LinkBudgetResult:
    """Evaluate a cascaded RF link budget using existing SymPy-verified bound formulas."""
    anchor_dir = (Path(base_dir) if base_dir is not None else Path.cwd()).resolve()
    chain_assumptions: list[str] = [
        f"chain_reference_temp_k = {spec.temp_k:.1f} K",
        "matched available-gain cascade (IEEE T0 = 290 K noise factor reference)",
    ]
    bw_hz = _resolve_bandwidth_hz(spec.bandwidth, spec.band)
    center_freq_hz = _resolve_center_freq_hz(spec.freq, spec.band)
    if center_freq_hz is None and spec.rf_link is not None:
        center_freq_hz = parse_frequency_hz(spec.rf_link.freq)
    band_hz = parse_band_hz(spec.band) if spec.band is not None else None

    measured_data: list[dict[str, Any] | None] = [
        _load_measured_stage(st, anchor_dir, center_freq_hz)
        if (st.sparam_path is not None or st.rfpack_path is not None)
        else None
        for st in spec.stages
    ]
    gamma_s_list, gamma_out_list, gamma_in_list = _propagate_budget_gammas(
        spec.stages, measured_data
    )

    pre_checks: list[CheckResult] = []
    rows: list[StageBudgetRow] = []
    friis_tuples: list[tuple[float, float]] = []
    delta_f_terms: list[float] = []
    excess_f_terms: list[float] = []
    g_lin_noise_before_list: list[float] = []
    f_linear_list: list[float | None] = []
    inv_iip3_terms: list[float | None] = []
    sqrt_inv_iip3_sum = 0.0
    inv_ip1db_sum = 0.0
    ip1db_seen_any = False

    gain_complete = True
    nf_complete = True
    iip3_complete = True
    ip1db_complete = True
    missing_nf_stages: list[str] = []
    missing_iip3_stages: list[str] = []
    missing_gain_stages: list[str] = []

    cum_g_db = 0.0
    cum_g_lin_prev = 1.0
    cum_g_noise_lin_prev = 1.0

    adc_enob_last: float | None = None
    adc_snr_last: float | None = None
    adc_eq_nf_last: float | None = None
    adc_headroom_last: float | None = None
    adc_stage_name: str | None = None

    p_in_ref_dbm: float | None = None
    if spec.input_power_dbm is not None:
        p_in_ref_dbm = _parse_dbm(spec.input_power_dbm)
    elif spec.targets.max_input_power_dbm is not None:
        p_in_ref_dbm = _parse_dbm(spec.targets.max_input_power_dbm)

    for idx, st in enumerate(spec.stages):
        st_temp_k = st.temp_k if st.temp_k is not None else spec.temp_k
        st_assumptions: list[str] = []
        md = measured_data[idx]
        source_kind: Literal["scalar", "touchstone", "rfpack"] = (
            md["source_kind"] if md is not None else "scalar"
        )
        source_sha256: str | None = md["source_sha256"] if md is not None else None
        eval_freq_hz: float | None = md["eval_freq_hz"] if md is not None else None
        noise_model: (
            Literal[
                "scalar",
                "passive_thermal",
                "ieee_noise_data",
                "adc_equivalent_nf",
                "out_of_scope",
            ]
            | None
        ) = None

        if md is not None:
            (
                vswr_in,
                mismatch_loss_db,
                available_gain_db,
                gamma_in_mag,
                gamma_out_mag,
                g_a_lin,
            ) = _evaluate_measured_stage(
                st,
                md,
                gamma_s_list[idx],
                gamma_out_list[idx],
                gamma_in_list[idx],
                source_kind,
                eval_freq_hz,
                st_assumptions,
                pre_checks,
            )
            g_db: float | None = available_gain_db
        else:
            vswr_in = mismatch_loss_db = available_gain_db = None
            gamma_in_mag = gamma_out_mag = g_a_lin = None
            g_db = _resolve_stage_gain_db(st)
        if g_db is None:
            gain_complete = False
            missing_gain_stages.append(st.name)
        g_lin_before = cum_g_lin_prev
        g_lin_noise_before = cum_g_noise_lin_prev
        g_lin_noise_before_list.append(g_lin_noise_before)
        cum_g_before_db = cum_g_db

        nf_db: float | None = None
        nf_source: str | None = None
        adc_enob = adc_snr_db = adc_eq_nf_db = adc_headroom_db = None
        if st.kind == "adc":
            adc_stage_name = st.name
            adc_enob, adc_snr_db, adc_eq_nf_db, adc_headroom_db = _evaluate_adc_stage(
                st,
                center_freq_hz,
                bw_hz,
                p_in_ref_dbm,
                gain_complete,
                cum_g_before_db,
                st_assumptions,
            )
            if adc_enob is not None:
                adc_enob_last = adc_enob
            if adc_snr_db is not None:
                adc_snr_last = adc_snr_db
            if adc_eq_nf_db is not None:
                adc_eq_nf_last = adc_eq_nf_db
            if adc_headroom_db is not None:
                adc_headroom_last = adc_headroom_db

        if md is not None and md["noise"] is not None:
            f_ieee = _ieee_noise_factor(md["noise"], gamma_s_list[idx])
            if f_ieee is not None:
                nf_db = linear_power_to_db(f_ieee)
                nf_source = "ieee_noise_data"
                noise_model = "ieee_noise_data"
                st_assumptions.append(
                    "IEEE NoiseData F(Gamma_S) evaluated from Fmin, Gamma_opt, Rn"
                )
            elif st.nf_db is not None:
                nf_db = parse_db(st.nf_db)
                nf_source = "explicit"
                noise_model = "scalar"
            else:
                nf_complete = False
                noise_model = "out_of_scope"
                missing_nf_stages.append(st.name)
        elif st.nf_db is not None:
            nf_db = parse_db(st.nf_db)
            nf_source = "explicit"
            noise_model = "scalar"
        elif st.kind in PASSIVE_STAGE_KINDS:
            if md is not None:
                if g_a_lin is not None and 0.0 < g_a_lin <= 1.0 + 1e-6:
                    loss_val = max(0.0, -linear_power_to_db(g_a_lin))
                    nf_db = linear_power_to_db(
                        compute_passive_loss_noise_factor(loss_val, physical_temp_k=st_temp_k)
                    )
                    nf_source = f"passive_thermal_{st_temp_k:g}K"
                    noise_model = "passive_thermal"
                    st_assumptions.append(
                        f"passive thermal noise factor from measured G_a loss={loss_val:.3f} dB "
                        f"at T={st_temp_k:.1f} K"
                    )
                else:
                    nf_complete = False
                    noise_model = "out_of_scope"
                    missing_nf_stages.append(st.name)
            else:
                loss_val = (
                    parse_db(st.loss_db)
                    if st.loss_db is not None
                    else (-g_db if (g_db is not None and g_db < 0.0) else 0.0)
                )
                nf_db = linear_power_to_db(
                    compute_passive_loss_noise_factor(loss_val, physical_temp_k=st_temp_k)
                )
                nf_source = f"passive_thermal_{st_temp_k:g}K"
                noise_model = "passive_thermal"
                st_assumptions.append(
                    f"passive thermal noise factor F = 1 + (L - 1)*({st_temp_k:.1f} K / 290 K) "
                    f"for loss={loss_val:.2f} dB"
                )
        elif st.kind == "adc" and adc_eq_nf_db is not None:
            nf_db = adc_eq_nf_db
            nf_source = "adc_equivalent_nf"
            noise_model = "adc_equivalent_nf"
        else:
            nf_complete = False
            noise_model = "out_of_scope"
            missing_nf_stages.append(st.name)

        iip3_dbm: float | None = None
        iip3_source: str | None = None
        if st.iip3_dbm is not None:
            iip3_dbm = _parse_dbm(st.iip3_dbm)
            iip3_source = "explicit_iip3"
        elif st.oip3_dbm is not None and g_db is not None:
            iip3_dbm = _parse_dbm(st.oip3_dbm) - g_db
            iip3_source = "oip3_minus_gain"
        elif st.memoryless_cubic_compressive and (
            st.ip1db_dbm is not None or (st.op1db_dbm is not None and g_db is not None)
        ):
            ip1_src = (
                _parse_dbm(st.ip1db_dbm)
                if st.ip1db_dbm is not None
                else _parse_dbm(st.op1db_dbm or 0.0) - (g_db or 0.0)
            )
            iip3_dbm = compute_cubic_iip3_from_p1db_dbm(ip1_src)
            iip3_source = "cubic_from_ip1db"
            st_assumptions.append(
                f"IIP3 derived via memoryless compressive cubic identity "
                f"(+{EXACT_CUBIC_IIP3_MINUS_IP1DB_DB:.4f} dB from IP1dB)"
            )
        elif st.kind in PASSIVE_STAGE_KINDS:
            iip3_source = "passive_linear_ideal"
            st_assumptions.append("passive linear stage assumed ideal linearity (1/IIP3 = 0)")
        else:
            iip3_complete = False
            missing_iip3_stages.append(st.name)

        ip1db_dbm: float | None = None
        if st.ip1db_dbm is not None:
            ip1db_dbm = _parse_dbm(st.ip1db_dbm)
        elif st.op1db_dbm is not None and g_db is not None:
            ip1db_dbm = _parse_dbm(st.op1db_dbm) - g_db
        elif st.memoryless_cubic_compressive and iip3_dbm is not None:
            ip1db_dbm = iip3_dbm - EXACT_CUBIC_IIP3_MINUS_IP1DB_DB

        row_cum_g_db: float | None = None
        row_cum_nf_db: float | None = None
        row_cum_iip3_dbm: float | None = None
        row_cum_ip1db_dbm: float | None = None

        g_noise_db: float | None = g_db
        if st.kind == "antenna" and g_db is not None:
            if st.loss_db is not None:
                g_noise_db = -parse_db(st.loss_db)
            elif g_db > 0.0 and st.nf_db is not None:
                g_noise_db = -max(0.0, parse_db(st.nf_db))
            else:
                g_noise_db = min(0.0, g_db)
            if g_db > 0.0:
                st_assumptions.append(
                    "passive antenna directivity excluded from Friis noise denominator "
                    f"(ohmic gain_noise={g_noise_db:.2f} dB)"
                )

        if g_db is not None and gain_complete:
            cum_g_db += g_db
            cum_g_lin_prev *= db_to_linear_power(g_db)
            g_noise_step = g_noise_db if g_noise_db is not None else 0.0
            cum_g_noise_lin_prev *= db_to_linear_power(g_noise_step)
            row_cum_g_db = cum_g_db

        if nf_complete and gain_complete and nf_db is not None and g_noise_db is not None:
            friis_tuples.append((nf_db, g_noise_db))
            row_cum_nf_db = compute_friis_nf_db(friis_tuples)
            f_i = db_to_linear_power(nf_db)
            delta_f_terms.append(f_i if idx == 0 else (f_i - 1.0) / g_lin_noise_before)
            excess_f_terms.append((f_i - 1.0) / g_lin_noise_before)
            f_linear_list.append(f_i)
        else:
            delta_f_terms.append(0.0)
            excess_f_terms.append(0.0)
            f_linear_list.append(None)

        if iip3_complete and gain_complete and g_db is not None:
            if iip3_dbm is not None:
                inv_term = g_lin_before / db_to_linear_power(iip3_dbm)
                inv_iip3_terms.append(inv_term)
                sqrt_inv_iip3_sum += math.sqrt(inv_term)
            else:
                inv_iip3_terms.append(0.0)
            if any(t is not None and t > 0.0 for t in inv_iip3_terms):
                all_pairs: list[tuple[float, float | None]] = [
                    (prev_row.gain_db or 0.0, prev_row.iip3_dbm) for prev_row in rows
                ] + [(g_db, iip3_dbm)]
                nl_indices = [k for k, (_g, ip) in enumerate(all_pairs) if ip is not None]
                if nl_indices:
                    g_lead_db = sum(all_pairs[k][0] for k in range(nl_indices[0]))
                    eff_stages: list[dict[str, float]] = []
                    for pos, k_idx in enumerate(nl_indices):
                        ip_val = all_pairs[k_idx][1]
                        assert ip_val is not None
                        seg_gain_db = (
                            sum(all_pairs[m][0] for m in range(k_idx, nl_indices[pos + 1]))
                            if pos + 1 < len(nl_indices)
                            else 0.0
                        )
                        eff_stages.append({"gain_db": seg_gain_db, "iip3_dbm": ip_val})
                    row_cum_iip3_dbm = compute_cascaded_iip3_dbm(eff_stages) - g_lead_db
        else:
            inv_iip3_terms.append(None)

        if ip1db_complete and gain_complete and g_db is not None:
            if ip1db_dbm is not None:
                ip1db_seen_any = True
                inv_ip1db_sum += g_lin_before / db_to_linear_power(ip1db_dbm)
            elif st.kind not in PASSIVE_STAGE_KINDS:
                ip1db_complete = False
            if ip1db_complete and ip1db_seen_any and inv_ip1db_sum > 0.0:
                row_cum_ip1db_dbm = linear_power_to_db(1.0 / inv_ip1db_sum)

        rows.append(
            StageBudgetRow(
                index=idx + 1,
                name=st.name,
                kind=st.kind,
                temp_k=st_temp_k,
                gain_db=round(g_db, 4) if g_db is not None else None,
                nf_db=round(nf_db, 4) if nf_db is not None else None,
                iip3_dbm=round(iip3_dbm, 4) if iip3_dbm is not None else None,
                ip1db_dbm=round(ip1db_dbm, 4) if ip1db_dbm is not None else None,
                cum_gain_db=round(row_cum_g_db, 4) if row_cum_g_db is not None else None,
                cum_nf_db=round(row_cum_nf_db, 4) if row_cum_nf_db is not None else None,
                cum_iip3_dbm=round(row_cum_iip3_dbm, 4) if row_cum_iip3_dbm is not None else None,
                cum_ip1db_dbm=(
                    round(row_cum_ip1db_dbm, 4) if row_cum_ip1db_dbm is not None else None
                ),
                iip3_source=iip3_source,
                nf_source=nf_source,
                adc_snr_db=round(adc_snr_db, 4) if adc_snr_db is not None else None,
                adc_enob=round(adc_enob, 4) if adc_enob is not None else None,
                adc_eq_nf_db=round(adc_eq_nf_db, 4) if adc_eq_nf_db is not None else None,
                adc_headroom_db=(
                    round(adc_headroom_db, 4) if adc_headroom_db is not None else None
                ),
                source_kind=source_kind,
                source_sha256=source_sha256,
                eval_freq_hz=round(eval_freq_hz, 2) if eval_freq_hz is not None else None,
                vswr_in=round(vswr_in, 4) if vswr_in is not None else None,
                mismatch_loss_db=(
                    round(mismatch_loss_db, 4) if mismatch_loss_db is not None else None
                ),
                available_gain_db=(
                    round(available_gain_db, 4) if available_gain_db is not None else None
                ),
                gamma_in_mag=round(gamma_in_mag, 6) if gamma_in_mag is not None else None,
                gamma_out_mag=round(gamma_out_mag, 6) if gamma_out_mag is not None else None,
                noise_model=noise_model,
                assumptions_checked=st_assumptions,
            )
        )
        chain_assumptions.extend(f"[{st.name}] {a}" for a in st_assumptions)

    total_gain_db = rows[-1].cum_gain_db if gain_complete else None
    total_nf_db = rows[-1].cum_nf_db if (nf_complete and gain_complete) else None
    total_iip3_dbm = (
        rows[-1].cum_iip3_dbm
        if (iip3_complete and gain_complete and rows[-1].cum_iip3_dbm is not None)
        else None
    )
    coherent_iip3_dbm = (
        round(-20.0 * math.log10(sqrt_inv_iip3_sum), 4)
        if (iip3_complete and gain_complete and sqrt_inv_iip3_sum > 0.0)
        else None
    )
    total_ip1db_dbm = (
        rows[-1].cum_ip1db_dbm
        if (ip1db_complete and gain_complete and ip1db_seen_any)
        else None
    )

    nf_bottleneck_stage, linearity_bottleneck_stage = _compute_budget_attributions(
        rows,
        nf_complete=nf_complete,
        gain_complete=gain_complete,
        iip3_complete=iip3_complete,
        delta_f_terms=delta_f_terms,
        excess_f_terms=excess_f_terms,
        g_lin_noise_before_list=g_lin_noise_before_list,
        f_linear_list=f_linear_list,
        inv_iip3_terms=inv_iip3_terms,
    )
    chain = _compute_chain_link_and_evm(
        spec,
        bw_hz=bw_hz,
        total_nf_db=total_nf_db,
        total_iip3_dbm=total_iip3_dbm,
        chain_assumptions=chain_assumptions,
    )
    checks = _build_budget_target_checks(
        spec,
        pre_checks,
        total_gain_db=total_gain_db,
        total_nf_db=total_nf_db,
        total_iip3_dbm=total_iip3_dbm,
        coherent_iip3_dbm=coherent_iip3_dbm,
        total_ip1db_dbm=total_ip1db_dbm,
        chain=chain,
        adc_headroom_last=adc_headroom_last,
        nf_bottleneck_stage=nf_bottleneck_stage,
        linearity_bottleneck_stage=linearity_bottleneck_stage,
        missing_nf_stages=missing_nf_stages,
        missing_iip3_stages=missing_iip3_stages,
        missing_gain_stages=missing_gain_stages,
    )

    bottleneck_stage: str | None = None
    failed_ids = {r.rule_id for r in checks if r.status == CheckStatus.FAIL}
    if failed_ids & {"budget.max_nf_db", "budget.max_mds_dbm"} and nf_bottleneck_stage:
        bottleneck_stage = nf_bottleneck_stage
    elif (
        failed_ids & {"budget.min_iip3_dbm", "budget.min_ip1db_dbm", "budget.min_sfdr_db"}
        and linearity_bottleneck_stage
    ):
        bottleneck_stage = linearity_bottleneck_stage
    elif "budget.min_adc_headroom_db" in failed_ids and adc_stage_name:
        bottleneck_stage = adc_stage_name
    else:
        best_score = 0.0
        for row in rows:
            score = max(
                float(row.excess_noise_contrib_frac or 0.0),
                float(row.distortion_contrib_frac or 0.0),
            )
            if score > best_score:
                best_score = score
                bottleneck_stage = row.name
        if bottleneck_stage is None:
            bottleneck_stage = nf_bottleneck_stage or linearity_bottleneck_stage

    overall_status, exit_code, has_hard = _compute_exit_code_and_status(checks)
    shannon_bps = chain["shannon_bps"]

    res = LinkBudgetResult(
        name=spec.name,
        description=spec.description,
        overall_status=overall_status,
        exit_code=exit_code,
        has_hard_violation=has_hard,
        temp_k=spec.temp_k,
        bandwidth_hz=bw_hz,
        center_freq_hz=center_freq_hz,
        band_hz=band_hz,
        total_gain_db=round(total_gain_db, 4) if total_gain_db is not None else None,
        total_nf_db=round(total_nf_db, 4) if total_nf_db is not None else None,
        total_iip3_dbm=round(total_iip3_dbm, 4) if total_iip3_dbm is not None else None,
        coherent_iip3_dbm=coherent_iip3_dbm,
        total_ip1db_dbm=round(total_ip1db_dbm, 4) if total_ip1db_dbm is not None else None,
        noise_floor_dbm=chain["noise_floor_dbm"],
        sfdr_db=chain["sfdr_db"],
        mds_dbm=chain["mds_dbm"],
        rx_power_dbm=chain["rx_power_dbm"],
        fspl_db=chain["fspl_db"],
        snr_db=chain["snr_db"],
        shannon_capacity_bps=round(shannon_bps, 2) if shannon_bps is not None else None,
        evm_floor_pct=chain["evm_floor_pct"],
        adc_enob=round(adc_enob_last, 4) if adc_enob_last is not None else None,
        adc_snr_db=round(adc_snr_last, 4) if adc_snr_last is not None else None,
        adc_eq_nf_db=round(adc_eq_nf_last, 4) if adc_eq_nf_last is not None else None,
        adc_headroom_db=round(adc_headroom_last, 4) if adc_headroom_last is not None else None,
        nf_bottleneck_stage=nf_bottleneck_stage,
        linearity_bottleneck_stage=linearity_bottleneck_stage,
        bottleneck_stage=bottleneck_stage,
        assumptions_checked=chain_assumptions,
        stages=rows,
        results=checks,
        metadata={
            "derived": True,
            "not_a_solver_result": True,
            "stage_count": len(rows),
            "missing_nf_stages": missing_nf_stages,
            "missing_iip3_stages": missing_iip3_stages,
            "missing_gain_stages": missing_gain_stages,
        },
    )
    json.dumps(res.model_dump(mode="json"), allow_nan=False)
    return res


def _kind_to_topology(kind: StageKind) -> DeviceTopology:
    mapping: dict[StageKind, DeviceTopology] = {
        "antenna": DeviceTopology.ANTENNA,
        "filter": DeviceTopology.FILTER,
        "lna": DeviceTopology.LNA,
        "pa": DeviceTopology.PA,
        "attenuator": DeviceTopology.INTERCONNECT,
        "mixer": DeviceTopology.GENERIC,
        "adc": DeviceTopology.GENERIC,
    }
    return mapping[kind]


def emit_stage_contracts(result: LinkBudgetResult, out_dir: str | Path) -> list[Path]:
    """Generate a validated schema_version='0.1' rf-contract.yaml per stage."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    band_str: tuple[str, str] | None = None
    if result.band_hz is not None:
        band_str = (f"{result.band_hz[0] / 1e9:g} GHz", f"{result.band_hz[1] / 1e9:g} GHz")
    elif result.center_freq_hz is not None:
        bw = (
            result.bandwidth_hz
            if result.bandwidth_hz is not None
            else result.center_freq_hz * 0.05
        )
        lo = max(1e3, result.center_freq_hz - 0.5 * bw)
        hi = result.center_freq_hz + 0.5 * bw
        band_str = (f"{lo / 1e9:g} GHz", f"{hi / 1e9:g} GHz")

    for row in result.stages:
        is_passive = row.kind in PASSIVE_STAGE_KINDS
        num_ports = 1 if row.kind == "antenna" else 2
        specs: list[dict[str, Any]] = []
        if band_str is not None and row.gain_db is not None and num_ports == 2:
            specs.append(
                {
                    "id": f"{_slugify(row.name)}_s21_budget",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": list(band_str),
                    "op": ">=",
                    "limit": f"{row.gain_db:.2f} dB",
                }
            )
        bounds_cfg: dict[str, dict[str, Any]] = {}
        if row.nf_db is not None and row.gain_db is not None:
            bounds_cfg["friis_noise"] = {
                "physical_temp_k": row.temp_k,
                "target_system_nf_db": row.nf_db + 0.5,
                "stages": [{"nf_db": row.nf_db, "gain_db": row.gain_db}],
            }
        doc: dict[str, Any] = {
            "schema_version": "0.1",
            "name": f"{result.name} — {row.name} ({row.kind})",
            "description": (
                f"Auto-emitted stage contract from link budget '{result.name}' "
                f"(stage {row.index}/{len(result.stages)})."
            ),
            "device": {
                "passive": is_passive,
                "reciprocal": is_passive,
                "linear_small_signal": row.kind != "pa",
                "num_ports": num_ports,
                "topology_class": _kind_to_topology(row.kind).value,
                "artifact_origin": "em_simulation",
            },
            "bounds": bounds_cfg,
            "specs": specs,
            "forensics": {
                "check_passivity": is_passive,
                "check_reciprocity": is_passive and num_ports >= 2,
                "check_causality": True,
                "causality_mode": "warn",
                "check_undersampling": True,
            },
        }
        validated = ContractSpec.model_validate(doc)
        out_path = dest / f"{row.index:02d}_{_slugify(row.name)}.yaml"
        out_path.write_text(
            yaml.safe_dump(
                validated.model_dump(mode="json", exclude_none=True),
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
        written.append(out_path)
    return written


def _interp_complex_2port(
    freqs_dst: np.ndarray, freqs_src: np.ndarray, s_src: np.ndarray
) -> np.ndarray:
    out = np.zeros((freqs_dst.size, 2, 2), dtype=np.complex128)
    for r in range(2):
        for c in range(2):
            re = np.interp(freqs_dst, freqs_src, s_src[:, r, c].real)
            im = np.interp(freqs_dst, freqs_src, s_src[:, r, c].imag)
            out[:, r, c] = re + 1j * im
    return out


def evaluate_broadband_mismatch_budget(
    stages: list[Any],
    *,
    freqs_hz: np.ndarray | None = None,
    z0_ohm: float = 50.0,
    passivity_tol: float = 1e-3,
    n_grid: int = 201,
) -> dict[str, Any]:
    """Compute broadband complex mismatch ripple via Redheffer star-product cascade.

    Refuses silent passivity clamping: any passive stage violating sigma_max(S) > 1 + tol
    returns HARD_VIOLATION (exit_code == 2).
    """
    from collections.abc import Mapping

    from rfauto_contract.checks.forensics import check_passivity
    from rfauto_contract.core.models import NetworkData
    from rfauto_contract.core.network_math import redheffer_star_2port
    from rfauto_contract.core.units import parse_bool

    if not stages:
        return {
            "schema_version": "1.0",
            "status": "OUT_OF_SCOPE",
            "exit_code": 0,
            "message": "Abstained: no cascade stages provided.",
            "derived": True,
        }

    net_list: list[tuple[str, NetworkData, bool]] = []
    scalar_list: list[tuple[int, str, float, float, float, bool]] = []
    for idx, st in enumerate(stages):
        if isinstance(st, NetworkData):
            if st.n_ports != 2:
                raise ValueError(f"Stage #{idx} NetworkData must be 2-port, got {st.n_ports}.")
            net_list.append((st.name or f"stage_{idx}", st, True))
        elif isinstance(st, Mapping):
            nm = str(st.get("name") or f"stage_{idx}")
            is_pas = parse_bool(st.get("passive", True), default=True)
            if isinstance(st.get("network"), NetworkData):
                nd = st["network"]
                if nd.n_ports != 2:
                    raise ValueError(f"Stage {nm!r} must be 2-port, got {nd.n_ports}.")
                net_list.append((nm, nd, is_pas))
            else:
                g_db = float(st.get("gain_db", 0.0))
                s11_db = float(st.get("s11_db", -20.0))
                s22_db = float(st.get("s22_db", -20.0))
                scalar_list.append((idx, nm, g_db, s11_db, s22_db, is_pas))
        else:
            raise TypeError(f"Unsupported stage entry type: {type(st).__name__}")

    # Hard passivity check on every passive measured/simulated stage (zero silent clamping).
    for nm, nd, is_pas in net_list:
        if not is_pas:
            continue
        nd_check = (
            renormalize_network(nd, z_ref=z0_ohm)
            if np.any(np.abs(nd.z0 - z0_ohm) > 1e-6)
            else nd
        )
        pas = check_passivity(nd_check, tol=passivity_tol)
        if pas.status == CheckStatus.FAIL:
            return {
                "schema_version": "1.0",
                "status": "HARD_VIOLATION",
                "tier": VerdictTier.HARD_VIOLATION.value,
                "exit_code": 2,
                "violating_stage": nm,
                "passivity_sigma_max": pas.measured,
                "worst_freq_hz": pas.worst_freq_hz,
                "message": (
                    f"HARD_VIOLATION: passive stage {nm!r} violates passivity "
                    f"(sigma_max={pas.measured:.6f}); refusing silent enforcement."
                ),
                "derived": True,
            }

    # Build common overlapping frequency grid
    if freqs_hz is not None:
        f_grid = np.asarray(freqs_hz, dtype=np.float64)
        if f_grid.size == 0 or not np.all(np.isfinite(f_grid)):
            raise ValueError("freqs_hz must be a non-empty finite array.")
        req_lo = float(np.min(f_grid))
        req_hi = float(np.max(f_grid))
        for nm, nd, _ in net_list:
            st_lo = float(nd.freq_hz[0])
            st_hi = float(nd.freq_hz[-1])
            if req_lo < st_lo * (1.0 - 1e-9) or req_hi > st_hi * (1.0 + 1e-9):
                return {
                    "schema_version": "1.0",
                    "status": "OUT_OF_SCOPE",
                    "exit_code": 0,
                    "out_of_range_stage": nm,
                    "requested_band_hz": [req_lo, req_hi],
                    "stage_band_hz": [st_lo, st_hi],
                    "message": (
                        f"Abstained: requested freqs_hz [{req_lo / 1e9:.4g}, "
                        f"{req_hi / 1e9:.4g}] GHz exceeds stage {nm!r} measured range "
                        f"[{st_lo / 1e9:.4g}, {st_hi / 1e9:.4g}] GHz."
                    ),
                    "derived": True,
                }
    elif net_list:
        f_lo = max(float(nd.freq_hz[0]) for _, nd, _ in net_list)
        f_hi = min(float(nd.freq_hz[-1]) for _, nd, _ in net_list)
        if f_hi <= f_lo:
            return {
                "schema_version": "1.0",
                "status": "OUT_OF_SCOPE",
                "exit_code": 0,
                "message": "Abstained: measured stages have no overlapping frequency band.",
                "derived": True,
            }
        f_grid = np.linspace(f_lo, f_hi, max(11, n_grid), dtype=np.float64)
    else:
        return {
            "schema_version": "1.0",
            "status": "OUT_OF_SCOPE",
            "exit_code": 0,
            "message": "Abstained: provide freqs_hz or at least one 2-port NetworkData stage.",
            "derived": True,
        }

    # Assemble stage S-matrices in original order
    s_cascade: np.ndarray | None = None
    scalar_map = {idx: (nm, g, s11, s22, pas) for idx, nm, g, s11, s22, pas in scalar_list}
    net_iter = iter(net_list)
    for idx in range(len(stages)):
        if idx in scalar_map:
            _, g_db, s11_db, s22_db, _ = scalar_map[idx]
            s_cur = np.zeros((f_grid.size, 2, 2), dtype=np.complex128)
            s_cur[:, 0, 0] = 10.0 ** (s11_db / 20.0)
            s_cur[:, 1, 1] = 10.0 ** (s22_db / 20.0)
            s_cur[:, 1, 0] = 10.0 ** (g_db / 20.0)
            s_cur[:, 0, 1] = min(1.0, 10.0 ** (-40.0 / 20.0))
        else:
            _, nd, _ = next(net_iter)
            nd_r = (
                renormalize_network(nd, z_ref=z0_ohm)
                if np.any(np.abs(nd.z0 - z0_ohm) > 1e-6)
                else nd
            )
            s_cur = _interp_complex_2port(f_grid, nd_r.freq_hz, nd_r.s)
        s_cascade = s_cur if s_cascade is None else redheffer_star_2port(s_cascade, s_cur)

    assert s_cascade is not None
    s21_mag = np.maximum(np.abs(s_cascade[:, 1, 0]), 1e-12)
    s11_mag = np.minimum(np.abs(s_cascade[:, 0, 0]), 0.999999)
    s22_mag = np.minimum(np.abs(s_cascade[:, 1, 1]), 0.999999)
    s21_db = 20.0 * np.log10(s21_mag)
    s11_db_arr = 20.0 * np.log10(np.maximum(s11_mag, 1e-12))
    s22_db_arr = 20.0 * np.log10(np.maximum(s22_mag, 1e-12))
    vswr_in = (1.0 + s11_mag) / (1.0 - s11_mag)
    vswr_out = (1.0 + s22_mag) / (1.0 - s22_mag)

    ripple_pp_db = float(np.max(s21_db) - np.min(s21_db))
    worst_idx = int(np.argmin(s21_db))
    out: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "PASS",
        "exit_code": 0,
        "z0_ohm": round(float(z0_ohm), 4),
        "n_freqs": int(f_grid.size),
        "f_min_hz": round(float(f_grid[0]), 2),
        "f_max_hz": round(float(f_grid[-1]), 2),
        "min_gain_db": round(float(np.min(s21_db)), 4),
        "max_gain_db": round(float(np.max(s21_db)), 4),
        "mismatch_ripple_pp_db": round(ripple_pp_db, 4),
        "worst_freq_hz": round(float(f_grid[worst_idx]), 2),
        "worst_vswr_in": round(float(np.max(vswr_in)), 4),
        "worst_vswr_out": round(float(np.max(vswr_out)), 4),
        "freq_hz": [round(float(f), 2) for f in f_grid],
        "s21_db": [round(float(v), 4) for v in s21_db],
        "s11_db": [round(float(v), 4) for v in s11_db_arr],
        "s22_db": [round(float(v), 4) for v in s22_db_arr],
        "derived": True,
    }
    json.dumps(out, allow_nan=False)
    return out


def evaluate_broadband_for_spec(
    spec: LinkBudgetSpec,
    *,
    base_dir: Path | None = None,
    z0_ohm: float = 50.0,
    passivity_tol: float = 1e-3,
    n_grid: int = 201,
) -> dict[str, Any]:
    """Build stage entries from a LinkBudgetSpec and run broadband Redheffer cascade."""
    from rfauto_contract.io.rfpack import load_rfpack
    from rfauto_contract.io.touchstone import load_touchstone

    entries: list[Any] = []
    for st in spec.stages:
        if st.kind == "adc":
            continue
        is_passive = st.kind in PASSIVE_STAGE_KINDS
        if st.sparam_path or st.rfpack_path:
            if st.rfpack_path:
                rp = Path(st.rfpack_path)
                if not rp.is_absolute() and base_dir is not None:
                    rp = (base_dir / rp).resolve()
                loaded = load_rfpack(rp)
                ts_bytes = loaded.get("touchstone_bytes")
                ts_name = str(loaded.get("touchstone_name") or "bundle.s2p")
                if not isinstance(ts_bytes, (bytes, bytearray)) or not ts_bytes:
                    raise LinkBudgetLoadError(
                        f"Stage {st.name!r} rfpack {rp} contains no Touchstone S-parameter data."
                    )
                import tempfile as _tempfile

                suffix = Path(ts_name).suffix or ".s2p"
                with _tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as _tf:
                    _tf.write(bytes(ts_bytes))
                    _tmp_ts = Path(_tf.name)
                try:
                    nd = load_touchstone(_tmp_ts)
                finally:
                    _tmp_ts.unlink(missing_ok=True)
            else:
                assert st.sparam_path is not None
                p = Path(st.sparam_path)
                if not p.is_absolute() and base_dir is not None:
                    p = (base_dir / p).resolve()
                nd = load_touchstone(p)
            entries.append({"name": st.name, "network": nd, "passive": is_passive})
        else:
            g_db = _resolve_stage_gain_db(st)
            if g_db is None:
                continue
            entries.append(
                {
                    "name": st.name,
                    "gain_db": float(g_db),
                    "s11_db": -20.0,
                    "s22_db": -20.0,
                    "passive": is_passive,
                }
            )
    has_net = any(isinstance(e, dict) and "network" in e for e in entries)
    freqs_hz: np.ndarray | None = None
    if not has_net:
        if spec.band is not None:
            f_lo, f_hi = parse_band_hz(spec.band)
            freqs_hz = np.linspace(f_lo, f_hi, max(11, n_grid), dtype=np.float64)
        else:
            f_c = _resolve_center_freq_hz(spec.freq, spec.band)
            bw = _resolve_bandwidth_hz(spec.bandwidth, spec.band)
            if f_c is not None and bw is not None:
                f_lo = max(1.0, f_c - 0.5 * bw)
                f_hi = f_c + 0.5 * bw
                freqs_hz = np.linspace(f_lo, f_hi, max(11, n_grid), dtype=np.float64)
    return evaluate_broadband_mismatch_budget(
        entries,
        freqs_hz=freqs_hz,
        z0_ohm=z0_ohm,
        passivity_tol=passivity_tol,
        n_grid=n_grid,
    )
