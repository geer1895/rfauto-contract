"""Core Pydantic v2 data models for declarative RF contracts and structured verdicts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from rfauto_contract.core.enums import (
    BenchmarkTier,
    CheckStatus,
    ComparisonOp,
    DeviceTopology,
    VerdictTier,
)
from rfauto_contract.core.units import parse_band_hz, parse_frequency_hz


@dataclass(frozen=True, slots=True)
class NoiseData:
    """Immutable container for 2-port noise parameters (Fmin, Gamma_opt, Rn)."""

    freq_hz: npt.NDArray[np.float64]  # shape: (Fn,), float64
    nfmin_db: npt.NDArray[np.float64]  # shape: (Fn,), float64
    gamma_opt: npt.NDArray[np.complex128]  # shape: (Fn,), complex128
    rn_ohm: npt.NDArray[np.float64]  # shape: (Fn,), float64
    z0_ohm: float = 50.0

    def __post_init__(self) -> None:
        freq_arr: npt.NDArray[np.float64] = np.array(self.freq_hz, dtype=np.float64, copy=True)
        nf_arr: npt.NDArray[np.float64] = np.array(self.nfmin_db, dtype=np.float64, copy=True)
        g_arr: npt.NDArray[np.complex128] = np.array(self.gamma_opt, dtype=np.complex128, copy=True)
        rn_arr: npt.NDArray[np.float64] = np.array(self.rn_ohm, dtype=np.float64, copy=True)
        if freq_arr.ndim != 1 or freq_arr.shape[0] < 1:
            raise ValueError(f"NoiseData.freq_hz must be non-empty 1D, got {freq_arr.shape}")
        n = int(freq_arr.shape[0])
        if nf_arr.shape != (n,) or g_arr.shape != (n,) or rn_arr.shape != (n,):
            raise ValueError("NoiseData arrays must all have identical 1D shape (Fn,).")
        if self.z0_ohm <= 0.0 or not np.isfinite(self.z0_ohm):
            raise ValueError(f"NoiseData.z0_ohm must be positive finite, got {self.z0_ohm!r}")
        for arr in (freq_arr, nf_arr, g_arr, rn_arr):
            arr.setflags(write=False)
        object.__setattr__(self, "freq_hz", freq_arr)
        object.__setattr__(self, "nfmin_db", nf_arr)
        object.__setattr__(self, "gamma_opt", g_arr)
        object.__setattr__(self, "rn_ohm", rn_arr)

    def integrity_issues(self) -> list[str]:
        """Return read-only physical/numerical integrity issues (empty list means clean).

        Checks: non-finite entries, non-ascending or duplicate frequencies, Fmin < 0 dB
        (noise factor below unity), |Gamma_opt| >= 1 (optimum source outside the passive
        Smith disc), Rn <= 0, and the Pospieszalski/Rothe-Dahlke PSD noise-correlation
        axiom 0 <= Fmin_lin - 1 <= 4 * N (where N = Rn * G_opt, accounting for Z0
        normalization). Construction never raises on these so forensics can report them
        instead of crashing at I/O time.
        """
        issues: list[str] = []
        finite_f = np.isfinite(self.freq_hz)
        if not bool(np.all(finite_f)):
            issues.append("noise freq_hz contains NaN/Inf")
        if not bool(np.all(np.isfinite(self.nfmin_db))):
            issues.append("nfmin_db contains NaN/Inf")
        if not bool(np.all(np.isfinite(self.gamma_opt))):
            issues.append("gamma_opt contains NaN/Inf")
        if not bool(np.all(np.isfinite(self.rn_ohm))):
            issues.append("rn_ohm contains NaN/Inf")
        if self.freq_hz.shape[0] > 1 and bool(np.all(finite_f)):
            steps = np.diff(self.freq_hz)
            if bool(np.any(steps == 0.0)):
                issues.append("noise freq_hz contains duplicate frequencies")
            if bool(np.any(steps < 0.0)):
                issues.append("noise freq_hz is not ascending")
        with np.errstate(invalid="ignore", over="ignore"):
            if bool(np.any(self.nfmin_db < 0.0)):
                issues.append("nfmin_db < 0 dB (noise factor below unity)")
            if bool(np.any(np.abs(self.gamma_opt) >= 1.0)):
                issues.append("|gamma_opt| >= 1 (outside passive Smith disc)")
            if bool(np.any(self.rn_ohm <= 0.0)):
                issues.append("rn_ohm <= 0")
            # Pospieszalski / Rothe-Dahlke / Lange PSD noise-correlation axiom:
            # 0 <= Fmin_lin - 1 <= 4 * N, with N = Rn * G_opt = (Rn / Z0) * (1 - |G|^2) / |1 + G|^2.
            valid_psd = (
                np.isfinite(self.nfmin_db)
                & np.isfinite(self.gamma_opt)
                & np.isfinite(self.rn_ohm)
                & (self.nfmin_db >= 0.0)
                & (np.abs(self.gamma_opt) < 1.0)
                & (self.rn_ohm > 0.0)
            )
            if bool(np.any(valid_psd)):
                fmin_lin = np.power(10.0, self.nfmin_db[valid_psd] / 10.0)
                g_sub = self.gamma_opt[valid_psd]
                rn_sub = self.rn_ohm[valid_psd]
                denom = np.maximum(np.abs(1.0 + g_sub) ** 2, 1e-15)
                g_opt_s = (1.0 - np.abs(g_sub) ** 2) / (self.z0_ohm * denom)
                n_lange = rn_sub * g_opt_s
                excess = (fmin_lin - 1.0) - 4.0 * n_lange
                if bool(np.any(excess > 1e-6)):
                    idx_bad = int(np.argmax(excess))
                    issues.append(
                        "Pospieszalski/Rothe-Dahlke PSD violation: "
                        f"Fmin_lin - 1 = {float(fmin_lin[idx_bad] - 1.0):.4f} > "
                        f"4*N = {float(4.0 * n_lange[idx_bad]):.4f} "
                        f"(N = {float(n_lange[idx_bad]):.4f})"
                    )
        return issues


@dataclass(frozen=True, slots=True)
class NetworkData:
    """Solver-agnostic immutable container for multi-port frequency-domain S-parameters.

    Note: Non-finite values (NaN/Inf) and non-monotonic frequencies are intentionally
    permitted at construction time so post-artifact forensics checks can inspect and
    report structured violations instead of crashing during I/O.
    """

    freq_hz: npt.NDArray[np.float64]  # shape: (F,), float64
    s: npt.NDArray[np.complex128]  # shape: (F, N, N), complex128
    z0: npt.NDArray[np.complex128]  # shape: (N,) or (F, N), complex128
    source_path: Path | None = None
    name: str = ""
    noise: NoiseData | None = None
    reference_issues: tuple[str, ...] = ()
    port_names: tuple[str, ...] = ()
    is_renormalized: bool | None = None
    header_warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        freq_arr: npt.NDArray[np.float64] = np.array(self.freq_hz, dtype=np.float64, copy=True)
        s_arr: npt.NDArray[np.complex128] = np.array(self.s, dtype=np.complex128, copy=True)
        z0_arr: npt.NDArray[np.complex128] = np.array(self.z0, dtype=np.complex128, copy=True)

        if freq_arr.ndim != 1 or freq_arr.shape[0] < 1:
            raise ValueError(
                f"freq_hz must be a non-empty 1D array, got shape {freq_arr.shape}"
            )
        n_freqs = int(freq_arr.shape[0])

        if s_arr.ndim != 3 or s_arr.shape[0] != n_freqs or s_arr.shape[1] != s_arr.shape[2]:
            raise ValueError(
                f"s must have shape ({n_freqs}, N, N), got shape {s_arr.shape}"
            )
        n_ports = int(s_arr.shape[1])
        if n_ports < 1:
            raise ValueError(f"s must have at least 1 port, got shape {s_arr.shape}")

        if z0_arr.shape not in {(n_ports,), (n_freqs, n_ports)}:
            raise ValueError(
                f"z0 must have shape ({n_ports},) or ({n_freqs}, {n_ports}), got {z0_arr.shape}"
            )

        freq_arr.setflags(write=False)
        s_arr.setflags(write=False)
        z0_arr.setflags(write=False)

        object.__setattr__(self, "freq_hz", freq_arr)
        object.__setattr__(self, "s", s_arr)
        object.__setattr__(self, "z0", z0_arr)
        object.__setattr__(self, "port_names", tuple(str(x) for x in self.port_names))
        object.__setattr__(self, "header_warnings", tuple(str(x) for x in self.header_warnings))

    @property
    def n_ports(self) -> int:
        return int(self.s.shape[1])

    @property
    def n_freqs(self) -> int:
        return int(self.freq_hz.shape[0])

    @property
    def is_finite(self) -> bool:
        """Return True iff freq_hz, s, and z0 contain only finite entries."""
        return bool(
            np.all(np.isfinite(self.freq_hz))
            and np.all(np.isfinite(self.s))
            and np.all(np.isfinite(self.z0))
        )

    @property
    def is_freq_strictly_ascending(self) -> bool:
        """Return True iff frequencies are finite and strictly monotonically increasing."""
        if not np.all(np.isfinite(self.freq_hz)):
            return False
        if self.n_freqs <= 1:
            return True
        return bool(np.all(np.diff(self.freq_hz) > 0.0))

    def z0_matrix(self) -> npt.NDArray[np.complex128]:
        """Return reference impedance broadcast to a read-only array of shape (F, N)."""
        if self.z0.ndim == 2:
            return self.z0
        mat: npt.NDArray[np.complex128] = np.broadcast_to(
            self.z0[np.newaxis, :], (self.n_freqs, self.n_ports)
        ).copy()
        mat.setflags(write=False)
        return mat


_TOPOLOGY_SYNONYMS: dict[str, DeviceTopology] = {
    "power_divider": DeviceTopology.DIVIDER,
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


def _normalize_topology_token(raw: str) -> str:
    return raw.strip().lower().replace("-", "_").replace(" ", "_")


class DeviceCapabilities(BaseModel):
    """Explicit physical declarations controlling rule routing & Assumptions-as-Code."""

    model_config = ConfigDict(extra="forbid")

    passive: bool
    reciprocal: bool
    linear_small_signal: bool = True
    num_ports: int = Field(ge=1)
    topology_class: DeviceTopology = DeviceTopology.GENERIC
    topology_subtype: str | None = None
    artifact_origin: Literal["em_simulation", "vna_measurement"] = "em_simulation"
    differential_pairs: list[tuple[int, int]] | None = None

    @model_validator(mode="before")
    @classmethod
    def _capture_topology_subtype(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        raw_topo = data.get("topology_class")
        if isinstance(raw_topo, str):
            norm = _normalize_topology_token(raw_topo)
            if norm in _TOPOLOGY_SYNONYMS and data.get("topology_subtype") is None:
                updated = dict(data)
                updated["topology_subtype"] = norm
                updated["topology_class"] = _TOPOLOGY_SYNONYMS[norm]
                return updated
        return data

    @field_validator("topology_class", mode="before")
    @classmethod
    def _normalize_topology_class(cls, value: Any) -> Any:
        if isinstance(value, str):
            norm = _normalize_topology_token(value)
            if norm in _TOPOLOGY_SYNONYMS:
                return _TOPOLOGY_SYNONYMS[norm]
            return norm
        return value

    @model_validator(mode="after")
    def _validate_differential_pairs(self) -> DeviceCapabilities:
        if self.differential_pairs is None:
            return self
        n_pairs = len(self.differential_pairs)
        if n_pairs < 1:
            raise ValueError("differential_pairs must specify at least 1 (p, n) pair.")
        flat = [p for pair in self.differential_pairs for p in pair]
        if len(set(flat)) != 2 * n_pairs or any(p < 1 or p > self.num_ports for p in flat):
            raise ValueError(
                f"differential_pairs must contain {2 * n_pairs} unique port indices in "
                f"[1, {self.num_ports}] (e.g. 2 pairs for 4-port, 4 for 8-port, 6 for 12-port)."
            )
        return self


class BenchmarkMetadata(BaseModel):
    """Optional metadata allowing any rf-contract.yaml to act as a benchmark task card."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    tier: BenchmarkTier
    prototype_family: str | None = None
    mutation_seed: int | None = None
    holdout: bool = False
    difficulty: str = "medium"
    tags: list[str] = Field(default_factory=list)
    paper_id: str | None = None
    published_date: str | None = None
    clarification_addendum: str | None = None


class ArtifactsSpec(BaseModel):
    """Artifact paths resolved relative to the directory containing rf-contract.yaml."""

    model_config = ConfigDict(extra="forbid")

    nominal: str | None = None
    secondary_solver: str | None = None
    corners: list[str] = Field(default_factory=list)


class SpecRuleConfig(BaseModel):
    """Declarative frequency-band assertion rule."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    description: str | None = None
    metric: str
    port_out: int | None = Field(default=None, ge=1)
    port_out_2: int | None = Field(default=None, ge=1)
    port_in: int | None = Field(default=None, ge=1)
    nominal_phase_diff_deg: float | None = None
    band: tuple[str | float, str | float]
    op: ComparisonOp
    limit: str | float

    @field_validator("band")
    @classmethod
    def _validate_band(
        cls, value: tuple[str | float, str | float]
    ) -> tuple[str | float, str | float]:
        parse_band_hz(value)
        return value

    @property
    def band_hz(self) -> tuple[float, float]:
        """Return the parsed (f_low_hz, f_high_hz) frequency band."""
        return parse_band_hz(self.band)


class ForensicsConfig(BaseModel):
    """S-parameter physical forensics and anti-reward-hacking gate configuration."""

    model_config = ConfigDict(extra="forbid")

    check_passivity: bool = True
    passivity_tol: float | None = Field(default=None, ge=0.0)
    check_reciprocity: bool = True
    reciprocity_tol: float | None = Field(default=None, ge=0.0)
    check_causality: bool = True
    causality_mode: Literal["warn", "fail", "off"] = "warn"
    causality_rmse_tol: float = Field(default=0.05, gt=0.0)
    check_undersampling: bool = True
    max_phase_step_deg: float = Field(default=60.0, gt=0.0, le=180.0)
    vna_noise_floor: str | float | None = None
    min_freq_points: int | None = Field(default=None, ge=2)
    max_freq_step: str | float | None = None

    @field_validator("max_freq_step")
    @classmethod
    def _validate_max_freq_step(cls, value: str | float | None) -> str | float | None:
        if value is not None:
            step_hz = parse_frequency_hz(value)
            if step_hz <= 0.0:
                raise ValueError(f"max_freq_step must be strictly positive, got {value!r}")
        return value


class CornersConfig(BaseModel):
    """Process-corner yield requirements."""

    model_config = ConfigDict(extra="forbid")

    min_yield: float = Field(default=1.0, ge=0.0, le=1.0)


class ArbitrationConfig(BaseModel):
    """Dual-solver cross-verification thresholds."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    band: tuple[str | float, str | float] | None = None
    max_mag_diff_db: float = Field(default=1.0, gt=0.0)
    max_complex_rel_err: float = Field(default=0.15, gt=0.0)
    max_center_freq_shift: str | float | None = None
    max_center_freq_shift_pct: float | None = Field(default=None, gt=0.0)
    max_port_delay_calibration: str | float | None = "10 ps"
    allow_port_polarity_flip_detect: bool = True

    @field_validator("band")
    @classmethod
    def _validate_band(
        cls, value: tuple[str | float, str | float] | None
    ) -> tuple[str | float, str | float] | None:
        if value is not None:
            parse_band_hz(value)
        return value

    @field_validator("max_center_freq_shift")
    @classmethod
    def _validate_max_center_freq_shift(
        cls, value: str | float | None
    ) -> str | float | None:
        if value is not None:
            shift_hz = parse_frequency_hz(value)
            if shift_hz <= 0.0:
                raise ValueError(
                    "max_center_freq_shift must be strictly positive, "
                    f"got {value!r} ({shift_hz} Hz)"
                )
        return value


class ContractSpec(BaseModel):
    """Top-level declarative RF contract (Executable Datasheet + Benchmark Task Card)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["0.1"] = "0.1"
    name: str = Field(min_length=1)
    description: str | None = None
    benchmark: BenchmarkMetadata | None = None
    device: DeviceCapabilities
    artifacts: ArtifactsSpec = Field(default_factory=ArtifactsSpec)
    bounds: dict[str, dict[str, Any]] = Field(default_factory=dict)
    specs: list[SpecRuleConfig] = Field(default_factory=list)
    forensics: ForensicsConfig = Field(default_factory=ForensicsConfig)
    corners: CornersConfig | None = None
    arbitration: ArbitrationConfig | None = None
    uncertainty: dict[str, Any] | None = None
    si_pi: dict[str, Any] | None = None
    pdn: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_spec_consistency(self) -> ContractSpec:
        seen_ids: set[str] = set()
        n_ports = self.device.num_ports
        for rule in self.specs:
            if rule.id in seen_ids:
                raise ValueError(f"Duplicate spec rule id: {rule.id!r}")
            seen_ids.add(rule.id)
            if rule.port_out is not None and rule.port_out > n_ports:
                raise ValueError(
                    f"Spec {rule.id!r} references port_out={rule.port_out}, "
                    f"exceeding device.num_ports={n_ports}"
                )
            if rule.port_in is not None and rule.port_in > n_ports:
                raise ValueError(
                    f"Spec {rule.id!r} references port_in={rule.port_in}, "
                    f"exceeding device.num_ports={n_ports}"
                )
        return self


class CheckResult(BaseModel):
    """OpenHTF-inspired structured adjudication measurement for humans, CI, and Agents."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    category: str
    tier: VerdictTier
    status: CheckStatus
    measured: float | None = None
    limit: float | None = None
    margin: float | None = None
    units: str = ""
    worst_freq_hz: float | None = None
    assumptions_checked: list[str] = Field(default_factory=list)
    provenance: str | None = None
    message: str = ""
    remediation_hint: str | None = None
    interpretation: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class RLVRRewardSummary(BaseModel):
    """Deterministic shaped reward components for future RLVR / benchmark analysis."""

    model_config = ConfigDict(extra="forbid")

    bounds_valid: float = Field(ge=0.0, le=1.0)
    forensics_score: float = Field(ge=0.0, le=1.0)
    spec_progress_score: float = Field(ge=-1.0, le=1.0)
    robustness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    arbitration_score: float | None = Field(default=None, ge=0.0, le=1.0)
    phys_gate: float = Field(default=1.0, ge=0.0, le=1.0)
    minimax_norm_margin: float | None = None
    total_reward: float = Field(default=0.0, ge=-0.5, le=1.0)


class ContractReport(BaseModel):
    """Complete deterministic output emitted by ContractRunner."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "0.1"
    contract_name: str
    contract_sha256: str | None = None
    task_id: str | None = None
    overall_status: CheckStatus
    exit_code: int
    has_hard_violation: bool = False
    worst_spec_margin: float | None = None
    corner_yield: float | None = None
    forensics_clean: bool = True
    results: list[CheckResult] = Field(default_factory=list)
    rlvr_reward: RLVRRewardSummary | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    def assert_pass(self) -> ContractReport:
        """Raise AssertionError with structured failure details if exit_code != 0."""
        if self.exit_code == 0:
            return self
        lines = [
            f"rf-contract '{self.contract_name}' failed "
            f"(status={self.overall_status.value}, exit_code={self.exit_code}):"
        ]
        for r in self.results:
            if r.status in (CheckStatus.FAIL, CheckStatus.ERROR):
                parts = [f"  - [{r.status.value}] {r.rule_id}: {r.message}"]
                if r.margin is not None:
                    parts.append(f"margin={r.margin:+.4g}")
                if r.worst_freq_hz is not None:
                    parts.append(f"worst_freq={r.worst_freq_hz/1e9:.4g} GHz")
                if r.remediation_hint:
                    parts.append(f"hint={r.remediation_hint}")
                lines.append(" | ".join(parts))
        raise AssertionError("\n".join(lines))
