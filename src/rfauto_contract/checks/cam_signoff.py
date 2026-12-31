"""Read-only manufacturing, LVS, RF-DFM & CAD-vs-CAM equivalence signoff referee.

Performs 4 deterministic read-only checks without mutating CAD/CAM/Touchstone inputs:
1. Geometric CAD-vs-CAM equivalence gate (copper layer count, scale |s-1| <= 1e-6,
   chirality det > 0, Hausdorff distance, XOR area ratio; HARD_VIOLATION -> exit 2
   on unit/scale error, mirror flip, or missing copper layer).
2. Clean-room 80-column IPC-D-356A (.d356) parser (317/327 records) + bare-board
   LVS net-compare (0 shorts, 0 opens, 0 swapped RF ports; HARD_VIOLATION -> exit 2).
3. RF stackup & DFM physical checks:
   - Via backdrill stub resonance: f_notch = c0 / (4 * l_stub_max * sqrt(eps_eff)) >= 1.5 * f_max.
   - Un-windowed LPI solder mask over RF lines (Delta Z0, Delta IL estimate).
   - Trapezoidal etch sidewall (45-75 deg) + Hammerstad/Huray foil roughness Z0 corners.
   - Ground via-fence pitch <= lambda_g(f_max) / 8 & reference-plane split guard.
4. Optional CAD-vs-CAM .sNp arbitration gate (|S_CAM - S_CAD|_max, TDR Delta Z0).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rfauto_contract.checks.arbitration import (
    _build_symmetric_overlap_grid,
    _calibrate_port_offsets_and_polarity,
)
from rfauto_contract.checks.time_domain import compute_tdr_profiles_batch
from rfauto_contract.core.enums import CheckStatus, VerdictTier
from rfauto_contract.core.models import CheckResult, NetworkData
from rfauto_contract.core.ports import infer_port_alignment
from rfauto_contract.core.renorm import renormalize_network
from rfauto_contract.core.text_io import read_text_auto
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone

C0_M_PER_S = 299_792_458.0
MU0_H_PER_M = 4.0e-7 * math.pi
SIGMA_CU_S_PER_M = 5.8e7


def compute_hammerstad_jensen_microstrip_z0(
    w_over_h: float,
    *,
    eps_r: float | None = None,
    eps_eff: float | None = None,
) -> tuple[float, float]:
    """Exact Hammerstad-Jensen microstrip Z0 (Ohm) and effective permittivity eps_eff.

    Implements both narrow (W/h <= 1) logarithmic and wide (W/h > 1) branches
    (Hammerstad 1975 / Pozar Eq. 3.195-3.196). Supply either bulk ``eps_r`` or
    effective ``eps_eff``.
    """
    u = float(w_over_h)
    if not math.isfinite(u) or u <= 0.0:
        raise ValueError(f"w_over_h must be finite and > 0, got {w_over_h!r}")
    if eps_r is not None:
        er = float(eps_r)
        if not math.isfinite(er) or er < 1.0:
            raise ValueError(f"eps_r must be finite and >= 1.0, got {eps_r!r}")
        base = (1.0 + 12.0 / u) ** (-0.5)
        if u <= 1.0:
            ee = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * (base + 0.04 * (1.0 - u) ** 2)
        else:
            ee = 0.5 * (er + 1.0) + 0.5 * (er - 1.0) * base
    elif eps_eff is not None:
        ee = float(eps_eff)
        if not math.isfinite(ee) or ee < 1.0:
            raise ValueError(f"eps_eff must be finite and >= 1.0, got {eps_eff!r}")
    else:
        raise ValueError("Specify either eps_r or eps_eff.")

    sqrt_ee = math.sqrt(ee)
    if u <= 1.0:
        z0 = (60.0 / sqrt_ee) * math.log(8.0 / u + 0.25 * u)
    else:
        z0 = (120.0 * math.pi) / (sqrt_ee * (u + 1.393 + 0.667 * math.log(u + 1.444)))
    return float(z0), float(ee)


def _parse_strict_int(raw: Any, label: str, *, min_val: int = 0) -> int:
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Invalid integer for {label}: {raw!r}")
    if isinstance(raw, float) and not math.isfinite(raw):
        raise ValueError(f"Non-finite integer for {label}: {raw!r}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for {label}: {raw!r}") from exc
    if isinstance(raw, float) and float(val) != raw:
        raise ValueError(f"Expected integer for {label}, got {raw!r}")
    if val < min_val:
        raise ValueError(f"{label} must be >= {min_val}, got {val}")
    return val


def _parse_strict_float(
    raw: Any, label: str, *, min_val: float | None = None, gt_zero: bool = False
) -> float:
    if isinstance(raw, bool) or raw is None:
        raise ValueError(f"Invalid float for {label}: {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float for {label}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float for {label}: {raw!r}")
    if gt_zero and val <= 0.0:
        raise ValueError(f"{label} must be > 0, got {val}")
    if min_val is not None and val < min_val:
        raise ValueError(f"{label} must be >= {min_val}, got {val}")
    return val


def _helm_cam_equiv_to_fields(doc: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Translate an ``rfauto-helm cam-equiv`` JSON dict into GeometricEquivSpec fields + dc_lvs."""
    if not isinstance(doc, dict):
        raise ValueError("helm cam-equiv payload must be a JSON object.")

    inner = doc.get("geometric_equiv_spec")
    if inner is not None and not isinstance(inner, dict):
        raise ValueError("geometric_equiv_spec must be a JSON object.")
    src: dict[str, Any] = inner if isinstance(inner, dict) else doc

    raw_lvs = doc.get("dc_lvs")
    if raw_lvs is None and inner is not None:
        raw_lvs = src.get("dc_lvs")
    dc_lvs: dict[str, Any] | None = raw_lvs if isinstance(raw_lvs, dict) else None

    if "expected_layer_count" in src and "ref_copper_layers" not in src:
        exp_layers = _parse_strict_int(
            src["expected_layer_count"], "expected_layer_count", min_val=1
        )
    else:
        raw_ref = src.get("ref_copper_layers")
        exp_layers = max(1, _parse_strict_int(raw_ref, "ref_copper_layers", min_val=0))

    if "actual_layer_count" in src and "cand_copper_layers" not in src:
        act_layers = _parse_strict_int(src["actual_layer_count"], "actual_layer_count", min_val=0)
    else:
        raw_cand = src.get("cand_copper_layers")
        act_layers = _parse_strict_int(raw_cand, "cand_copper_layers", min_val=0)

    if "max_hausdorff_um" in doc and "tol_hausdorff_um" in doc and inner is None:
        hausdorff_um = _parse_strict_float(
            src.get("max_hausdorff_um", 0.0), "max_hausdorff_um", min_val=0.0
        )
        tol_hausdorff_um = _parse_strict_float(
            src.get("tol_hausdorff_um", 5.0), "tol_hausdorff_um", min_val=0.0
        )
    elif "hausdorff_um" in src and "max_hausdorff_um" in src and "tol_hausdorff_um" not in src:
        hausdorff_um = _parse_strict_float(
            src.get("hausdorff_um", 0.0), "hausdorff_um", min_val=0.0
        )
        tol_hausdorff_um = _parse_strict_float(
            src.get("max_hausdorff_um", 5.0), "max_hausdorff_um", min_val=0.0
        )
    else:
        hausdorff_um = _parse_strict_float(
            src.get("max_hausdorff_um", src.get("hausdorff_um", 0.0)),
            "max_hausdorff_um",
            min_val=0.0,
        )
        tol_hausdorff_um = _parse_strict_float(
            src.get("tol_hausdorff_um", 5.0),
            "tol_hausdorff_um",
            min_val=0.0,
        )

    if "xor_ratio" in src and "max_xor_ratio" in src and "tol_xor_ratio" not in src:
        xor_ratio = min(
            _parse_strict_float(src.get("xor_ratio", 0.0), "xor_ratio", min_val=0.0), 1.0
        )
        tol_xor_ratio = min(
            _parse_strict_float(src.get("max_xor_ratio", 0.005), "max_xor_ratio", min_val=0.0),
            1.0,
        )
    else:
        xor_ratio = min(
            _parse_strict_float(
                src.get("max_xor_ratio", src.get("xor_ratio", 0.0)),
                "max_xor_ratio",
                min_val=0.0,
            ),
            1.0,
        )
        tol_xor_ratio = min(
            _parse_strict_float(
                src.get("tol_xor_ratio", 0.005), "tol_xor_ratio", min_val=0.0
            ),
            1.0,
        )

    raw_chir = src.get(
        "chirality_determinant",
        src.get("chirality_det", doc.get("chirality_determinant", 1.0)),
    )
    chirality_det = _parse_strict_float(raw_chir, "chirality_determinant")

    axis_scales: list[float] = []
    for sk in ("scale_x", "scale_y", "scale_z"):
        sv = src.get(sk, doc.get(sk) if inner is not None else None)
        if sv is not None:
            axis_scales.append(_parse_strict_float(sv, sk, gt_zero=True))
    if axis_scales:
        # Pick the axis deviating most from 1.0 so anisotropic 2x / 0.5x never cancels.
        scale_factor = max(axis_scales, key=lambda v: abs(v - 1.0))
    elif src.get("scale_factor") is not None:
        scale_factor = _parse_strict_float(src["scale_factor"], "scale_factor", gt_zero=True)
    else:
        scale_factor = 1.0

    scale_match = src.get("scale_match", doc.get("scale_match"))
    if scale_match is False:
        scale_tol = 1.0e-6
    elif src.get("scale_tol") is not None:
        scale_tol = _parse_strict_float(src["scale_tol"], "scale_tol", gt_zero=True)
    else:
        scale_tol = 1.0e-6

    fields: dict[str, Any] = {
        "expected_layer_count": exp_layers,
        "actual_layer_count": act_layers,
        "scale_factor": scale_factor,
        "chirality_det": chirality_det,
        "hausdorff_um": hausdorff_um,
        "xor_ratio": xor_ratio,
        "scale_tol": scale_tol,
        "max_hausdorff_um": tol_hausdorff_um,
        "max_xor_ratio": tol_xor_ratio,
    }
    if src.get("transform_matrix_2x2") is not None:
        fields["transform_matrix_2x2"] = src["transform_matrix_2x2"]
    return fields, dc_lvs


def convert_helm_cam_equiv(
    doc: dict[str, Any],
) -> tuple[GeometricEquivSpec, dict[str, Any] | None]:
    """Convert an ``rfauto-helm cam-equiv`` JSON dict into (GeometricEquivSpec, dc_lvs)."""
    fields, dc_lvs = _helm_cam_equiv_to_fields(doc)
    return GeometricEquivSpec.model_validate(fields), dc_lvs


class GeometricEquivSpec(BaseModel):
    """CAD-vs-CAM geometric equivalence summary emitted by layout/CAM tooling."""

    model_config = ConfigDict(extra="forbid")

    expected_layer_count: int = Field(ge=1)
    actual_layer_count: int = Field(ge=0)
    scale_factor: float = Field(default=1.0, gt=0.0)
    chirality_det: float = Field(default=1.0)
    transform_matrix_2x2: tuple[tuple[float, float], tuple[float, float]] | None = None
    hausdorff_um: float = Field(default=0.0, ge=0.0)
    xor_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    scale_tol: float = Field(default=1.0e-6, gt=0.0)
    max_hausdorff_um: float = Field(default=5.0, ge=0.0)
    max_xor_ratio: float = Field(default=0.005, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_helm_cam_equiv(cls, data: Any) -> Any:
        if isinstance(data, dict) and (
            "geometric_equiv_spec" in data
            or {"ref_copper_layers", "cand_copper_layers", "tol_hausdorff_um"}.issubset(
                data.keys()
            )
        ):
            fields, _ = _helm_cam_equiv_to_fields(data)
            return fields
        return data


class StackupDfmSpec(BaseModel):
    """RF stackup & DFM physical verification parameters."""

    model_config = ConfigDict(extra="forbid")

    f_max_hz: float = Field(gt=0.0)
    eps_eff: float = Field(ge=1.0)
    bulk_eps_r: float | None = Field(default=None, ge=1.0)
    z0_nominal_ohm: float = Field(default=50.0, gt=0.0)
    # Via backdrill stub resonance
    l_stub_max_mm: float | None = Field(default=None, ge=0.0)
    min_backdrill_ratio: float = Field(default=1.5, gt=0.0)
    # Solder mask over RF lines
    solder_mask_windowed: bool = True
    mask_er: float = Field(default=3.6, ge=1.0)
    mask_loss_tan: float = Field(default=0.025, ge=0.0)
    mask_thickness_um: float = Field(default=20.0, ge=0.0)
    substrate_height_um: float = Field(default=127.0, gt=0.0)
    rf_line_length_mm: float = Field(default=25.0, ge=0.0)
    max_solder_mask_delta_z0_ohm: float = Field(default=3.0, ge=0.0)
    max_solder_mask_delta_il_db: float = Field(default=0.5, ge=0.0)
    # Etch sidewall & foil roughness
    etch_sidewall_deg: float | None = Field(default=None, gt=0.0, lt=90.0)
    etch_sidewall_min_deg: float = Field(default=45.0, gt=0.0, lt=90.0)
    etch_sidewall_max_deg: float = Field(default=75.0, gt=0.0, lt=90.0)
    copper_thickness_um: float = Field(default=35.0, gt=0.0)
    trace_width_um: float = Field(default=250.0, gt=0.0)
    foil_rq_um: float = Field(default=0.8, ge=0.0)
    huray_sphere_radius_um: float | None = Field(default=None, gt=0.0)
    huray_surface_ratio: float | None = Field(default=None, ge=0.0)
    max_z0_corner_delta_ohm: float = Field(default=5.0, ge=0.0)
    # Ground via-fence & reference-plane split guard
    via_fence_pitch_mm: float | None = Field(default=None, gt=0.0)
    max_via_fence_lambda_frac: float = Field(default=0.125, gt=0.0, le=0.5)
    ref_plane_splits_crossed: int = Field(default=0, ge=0)


class LvsExpectationSpec(BaseModel):
    """Expected net connectivity and RF port assignments for bare-board LVS.

    Note: ``expected_nets`` must enumerate ALL connected named nets present in the
    IPC-D-356A file (including ground and power nets such as ``GND``); unlisted
    connected nets are flagged as ``extra_nets`` (HARD_VIOLATION).
    """

    model_config = ConfigDict(extra="forbid")

    expected_nets: dict[str, list[str]] = Field(default_factory=dict)
    rf_ports: dict[str, str] = Field(default_factory=dict)


class SnpArbitrationThresholds(BaseModel):
    """Thresholds for optional CAD-vs-CAM Touchstone S-parameter arbitration."""

    model_config = ConfigDict(extra="forbid")

    max_delta_s_abs: float = Field(default=0.05, gt=0.0, le=2.0)
    max_tdr_delta_z0_ohm: float = Field(default=3.0, gt=0.0)
    z_ref_ohm: float = Field(default=50.0, gt=0.0)


class SubBoardSignoffSpec(BaseModel):
    """Per-sub-board CAM signoff specification (strict, non-recursive)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    geometric_equiv: GeometricEquivSpec | None = None
    lvs: LvsExpectationSpec | None = None
    stackup_dfm: StackupDfmSpec | None = None
    snp_thresholds: SnpArbitrationThresholds | None = None


class CamSignoffManifest(BaseModel):
    """Strict input manifest for `rfauto-contract cam-signoff`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    design_name: str = "unnamed_rf_board"
    geometric_equiv: GeometricEquivSpec | None = None
    lvs: LvsExpectationSpec | None = None
    stackup_dfm: StackupDfmSpec | None = None
    snp_thresholds: SnpArbitrationThresholds = Field(default_factory=SnpArbitrationThresholds)
    sub_boards: list[SubBoardSignoffSpec] | None = None

    @model_validator(mode="after")
    def _check_non_empty_name(self) -> CamSignoffManifest:
        if not self.design_name.strip():
            raise ValueError("design_name must be non-empty.")
        return self


@dataclass(frozen=True, slots=True)
class Ipc356Record:
    """Single IPC-D-356A test record (317 through-hole / 327 SMT)."""

    record_type: str
    net_name: str
    refdes: str
    pin: str
    endpoint_id: str
    x_coord: str
    y_coord: str
    raw_line: str


def _parse_xy_token(tail: str, raw: str, prefix: str) -> str:
    # Public IPC-D-356A fixed-column coordinates: X at cols 41:49, Y at cols 49:57.
    if prefix == "X" and len(raw) >= 49 and raw[41] == "X":
        cand = raw[41:49].strip()
        if re.fullmatch(r"X[+-]?\d+", cand):
            return cand
    if prefix == "Y" and len(raw) >= 57 and raw[49] == "Y":
        cand = raw[49:57].strip()
        if re.fullmatch(r"Y[+-]?\d+", cand):
            return cand
    # Fallback for compact / non-padded test records: match prefix + optional sign + digits.
    m = re.search(rf"{prefix}[+-]?\d+", tail)
    return m.group(0) if m else ""


def parse_ipc356_d356(text: str) -> list[Ipc356Record]:
    """Clean-room parser for 80-column IPC-D-356A bare-board netlist test records.

    Parses record types ``317`` (through-hole) and ``327`` (SMT) using fixed
    column slices defined by the public IPC-D-356A format:
      - cols 0:3   record type (317 / 327)
      - cols 3:17  net name (up to 14 chars; long aliases resolved via ``P  NNAME``)
      - cols 20:26 reference designator
      - cols 27:31 pin number
      - cols 41:49 X coordinate, cols 49:57 Y coordinate (with compact fallback)
    Comment lines (``C``), parameter lines (``P``), blank lines, and end marker
    (``999``) are skipped (with ``P  NNAME`` alias mapping applied).
    Non-empty malformed test records raise ``ValueError``.
    """
    nname_aliases: dict[str, str] = {}
    records: list[Ipc356Record] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        rec_type = raw[:3].strip()
        if rec_type == "P" or raw.startswith(("P ", "P\t")):
            m_alias = re.match(r"^P\s+NNAME\S*\s+(\S+)\s+(.+)$", raw.strip())
            if m_alias:
                nname_aliases[m_alias.group(1).strip()] = m_alias.group(2).strip()
            continue
        if rec_type in ("C", "999") or raw.startswith(("C ", "C\t")):
            continue
        if rec_type in ("317", "327"):
            if len(raw) < 31:
                raise ValueError(
                    f"IPC-D-356A line {lineno}: {rec_type} record truncated "
                    f"(len={len(raw)} < 31): {raw!r}"
                )
            net_name = raw[3:17].strip()
            net_name = nname_aliases.get(net_name, net_name)
            refdes = raw[20:26].strip()
            pin = raw[27:31].strip()
            if not net_name:
                raise ValueError(
                    f"IPC-D-356A line {lineno}: {rec_type} record missing net name."
                )
            tail = raw[31:]
            x_coord = _parse_xy_token(tail, raw, "X")
            y_coord = _parse_xy_token(tail, raw, "Y")
            if not refdes:
                raise ValueError(
                    f"IPC-D-356A line {lineno}: {rec_type} record missing refdes."
                )
            if not pin:
                if refdes.upper() == "VIA":
                    endpoint_id = (
                        f"VIA@{x_coord},{y_coord}"
                        if (x_coord or y_coord)
                        else f"VIA.{lineno}"
                    )
                else:
                    raise ValueError(
                        f"IPC-D-356A line {lineno}: {rec_type} record missing refdes/pin "
                        f"(refdes={refdes!r}, pin={pin!r})."
                    )
            else:
                endpoint_id = f"{refdes}.{pin}"
            records.append(
                Ipc356Record(
                    record_type=rec_type,
                    net_name=net_name,
                    refdes=refdes,
                    pin=pin,
                    endpoint_id=endpoint_id,
                    x_coord=x_coord,
                    y_coord=y_coord,
                    raw_line=raw,
                )
            )
            continue
        if rec_type.isdigit() and len(rec_type) == 3:
            # Skip other valid 3-digit IPC-D-356A records (e.g. 367/377/389) honestly.
            continue
        raise ValueError(
            f"IPC-D-356A line {lineno}: unrecognized record header {raw[:10]!r}."
        )
    return records


def _check_geometric_equiv(spec: GeometricEquivSpec) -> CheckResult:
    hard_issues: list[str] = []
    soft_issues: list[str] = []

    scale = spec.scale_factor
    chirality = spec.chirality_det
    anisotropy_ratio = 1.0
    if spec.transform_matrix_2x2 is not None:
        (a, b), (c, d) = spec.transform_matrix_2x2
        mat = np.array([[a, b], [c, d]], dtype=np.float64)
        det = float(a * d - b * c)
        chirality = det
        # Use singular values (sigma_max, sigma_min) instead of sqrt(|det|) so
        # area-preserving anisotropic stretches (e.g. diag(2, 0.5)) are caught honestly.
        sv = np.linalg.svd(mat, compute_uv=False)
        sigma_max, sigma_min = float(sv[0]), float(sv[1])
        anisotropy_ratio = sigma_max / max(sigma_min, 1e-15)
        sv_scale = max((sigma_max, sigma_min), key=lambda v: abs(v - 1.0))
        if abs(spec.scale_factor - 1.0) <= 1e-15 or abs(sv_scale - 1.0) > abs(scale - 1.0):
            scale = sv_scale

    if spec.actual_layer_count != spec.expected_layer_count:
        hard_issues.append(
            f"Copper layer count mismatch: actual={spec.actual_layer_count} "
            f"vs expected={spec.expected_layer_count}."
        )
    if abs(scale - 1.0) > spec.scale_tol:
        hard_issues.append(
            f"Scale/unit error: scale={scale:.9g} (|s-1|={abs(scale - 1.0):.3e} "
            f"> tol {spec.scale_tol:.3e})."
        )
    if chirality <= 0.0 or not math.isfinite(chirality):
        hard_issues.append(
            f"Mirror/chirality violation: det={chirality:.6g} <= 0."
        )
    if spec.hausdorff_um > spec.max_hausdorff_um:
        soft_issues.append(
            f"Hausdorff deviation {spec.hausdorff_um:.3f} um > {spec.max_hausdorff_um:.3f} um."
        )
    if spec.xor_ratio > spec.max_xor_ratio:
        soft_issues.append(
            f"XOR area ratio {spec.xor_ratio:.5f} > {spec.max_xor_ratio:.5f}."
        )

    details: dict[str, Any] = {
        "expected_layer_count": spec.expected_layer_count,
        "actual_layer_count": spec.actual_layer_count,
        "scale_factor": scale,
        "scale_error": abs(scale - 1.0),
        "anisotropy_ratio": anisotropy_ratio,
        "chirality_det": chirality,
        "hausdorff_um": spec.hausdorff_um,
        "xor_ratio": spec.xor_ratio,
        "hard_issues": hard_issues,
        "soft_issues": soft_issues,
    }
    if hard_issues:
        return CheckResult(
            rule_id="checks.cam.geometric_equiv",
            category="cam",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=abs(scale - 1.0),
            limit=spec.scale_tol,
            margin=-1.0,
            units="ratio",
            message="Geometric CAD-vs-CAM HARD_VIOLATION: " + "; ".join(hard_issues),
            remediation_hint=(
                "Verify Gerber/ODB++/IPC-2581 units (mm vs mil), copper layer stack order, "
                "and top/bottom mirror polarity before fabrication release."
            ),
            details=details,
        )
    if soft_issues:
        return CheckResult(
            rule_id="checks.cam.geometric_equiv",
            category="cam",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.FAIL,
            measured=max(spec.hausdorff_um, spec.xor_ratio),
            limit=spec.max_hausdorff_um,
            margin=spec.max_hausdorff_um - spec.hausdorff_um,
            units="um",
            message="Geometric CAD-vs-CAM tolerance exceeded: " + "; ".join(soft_issues),
            remediation_hint=(
                "Inspect polygon export arc tolerance, copper pour fill parity, and "
                "Boolean cleaning slivers between CAD and CAM outputs."
            ),
            details=details,
        )
    return CheckResult(
        rule_id="checks.cam.geometric_equiv",
        category="cam",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS,
        measured=spec.hausdorff_um,
        limit=spec.max_hausdorff_um,
        margin=spec.max_hausdorff_um - spec.hausdorff_um,
        units="um",
        message=(
            f"Geometric CAD-vs-CAM equivalence PASS "
            f"(layers={spec.actual_layer_count}, scale={scale:.9g}, "
            f"det={chirality:.6g}, hausdorff={spec.hausdorff_um:.3f} um, "
            f"xor={spec.xor_ratio:.5f})."
        ),
        details=details,
    )


def _check_ipc356_lvs(
    records: list[Ipc356Record],
    lvs: LvsExpectationSpec | None,
) -> CheckResult:
    actual_net_to_pins: dict[str, set[str]] = {}
    actual_pin_to_net: dict[str, str] = {}
    conflicts: list[str] = []
    nc_counter = 0
    for rec in records:
        # IPC-D-356A "N/C" marks isolated/no-connect features, never a shared copper net.
        is_nc = rec.net_name.strip().upper() == "N/C"
        net_key = f"N/C#{nc_counter}" if is_nc else rec.net_name
        if is_nc:
            nc_counter += 1
        prev = actual_pin_to_net.get(rec.endpoint_id)
        if prev is not None and not (is_nc and prev.startswith("N/C#")):
            if prev != net_key:
                conflicts.append(
                    f"Endpoint {rec.endpoint_id} assigned to multiple IPC nets: "
                    f"{prev!r} vs {rec.net_name!r}."
                )
            else:
                conflicts.append(
                    f"Duplicate endpoint assignment for {rec.endpoint_id} on net {rec.net_name!r}."
                )
        actual_pin_to_net[rec.endpoint_id] = net_key
        actual_net_to_pins.setdefault(net_key, set()).add(rec.endpoint_id)
    named_net_count = sum(1 for k in actual_net_to_pins if not k.startswith("N/C#"))

    if lvs is None or (not lvs.expected_nets and not lvs.rf_ports):
        return CheckResult(
            rule_id="checks.cam.ipc356_lvs",
            category="cam",
            tier=VerdictTier.HARD_VIOLATION if conflicts else VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE if not conflicts else CheckStatus.FAIL,
            message=(
                f"Parsed {len(records)} IPC-D-356A record(s) across "
                f"{named_net_count} net(s); no expected_nets supplied for LVS compare."
                if not conflicts
                else "IPC-D-356A internal short/conflict: " + "; ".join(conflicts)
            ),
            details={
                "record_count": len(records),
                "actual_net_count": named_net_count,
                "nc_feature_count": nc_counter,
                "conflicts": conflicts,
            },
        )

    expected_pin_to_net: dict[str, str] = {}
    for net_name, pins in lvs.expected_nets.items():
        for pin in pins:
            expected_pin_to_net[pin.strip()] = net_name.strip()

    shorts: list[dict[str, Any]] = []
    opens: list[dict[str, Any]] = []
    swapped_ports: list[dict[str, Any]] = []

    # Detect shorts: one actual net merges pins from >= 2 expected nets.
    for act_net, act_pins in sorted(actual_net_to_pins.items()):
        exp_nets = sorted(
            {expected_pin_to_net[p] for p in act_pins if p in expected_pin_to_net}
        )
        if len(exp_nets) > 1:
            shorts.append({"actual_net": act_net, "merged_expected_nets": exp_nets})

    # Detect opens and extra pins attached to expected nets.
    extra_pins: list[dict[str, Any]] = []
    for exp_net, exp_pins_list in sorted(lvs.expected_nets.items()):
        exp_pins = [p.strip() for p in exp_pins_list]
        exp_pin_set = set(exp_pins)
        missing = sorted(p for p in exp_pins if p not in actual_pin_to_net)
        present_nets = sorted({actual_pin_to_net[p] for p in exp_pins if p in actual_pin_to_net})
        if missing or len(present_nets) > 1:
            opens.append(
                {
                    "expected_net": exp_net,
                    "missing_pins": missing,
                    "split_actual_nets": present_nets,
                }
            )
        act_on_net = actual_net_to_pins.get(exp_net, set())
        unexpected = sorted(p for p in act_on_net if p not in exp_pin_set)
        if unexpected:
            extra_pins.append({"expected_net": exp_net, "extra_pins": unexpected})

    # Detect unlisted extra named nets not declared in expected_nets.
    extra_nets = sorted(
        net_name
        for net_name in actual_net_to_pins
        if not net_name.startswith("N/C#") and net_name not in lvs.expected_nets
    )

    # Detect swapped RF ports: rf_ports maps port_label -> expected net or endpoint.
    if lvs.rf_ports:
        expected_port_by_pin: dict[str, str] = {}
        expected_port_by_net: dict[str, str] = {}
        for port_id, target in lvs.rf_ports.items():
            t = target.strip()
            if "." in t:
                expected_port_by_pin[t] = port_id
            else:
                expected_port_by_net[t] = port_id
        for port_id, target in sorted(lvs.rf_ports.items()):
            t = target.strip()
            if "." in t:
                pin_act_net = actual_pin_to_net.get(t)
                if pin_act_net is None:
                    swapped_ports.append(
                        {"port": port_id, "endpoint": t, "reason": "endpoint_missing"}
                    )
                else:
                    # Check if this actual net carries another RF port's expected net.
                    pin_exp_net = expected_pin_to_net.get(t)
                    if pin_exp_net is not None and pin_act_net != pin_exp_net:
                        other = expected_port_by_net.get(pin_act_net)
                        swapped_ports.append(
                            {
                                "port": port_id,
                                "endpoint": t,
                                "expected_net": pin_exp_net,
                                "actual_net": pin_act_net,
                                "swapped_with": other,
                            }
                        )
            else:
                # Port mapped to expected net name: check all pins of that expected net.
                exp_pins = [p.strip() for p in lvs.expected_nets.get(t, [])]
                act_nets = sorted(
                    {actual_pin_to_net[p] for p in exp_pins if p in actual_pin_to_net}
                )
                if exp_pins and (len(act_nets) != 1 or act_nets[0] != t):
                    swapped_ports.append(
                        {
                            "port": port_id,
                            "expected_net": t,
                            "actual_nets": act_nets,
                        }
                    )
                elif not exp_pins and t not in actual_net_to_pins:
                    swapped_ports.append(
                        {"port": port_id, "expected_net": t, "reason": "net_missing"}
                    )
                elif act_nets:
                    # Check whether any pin on the actual net belongs to a different RF port.
                    for p in actual_net_to_pins.get(act_nets[0], set()):
                        other_p = expected_port_by_pin.get(p)
                        if other_p is not None and other_p != port_id:
                            swapped_ports.append(
                                {
                                    "port": port_id,
                                    "expected_net": t,
                                    "actual_net": act_nets[0],
                                    "swapped_with": other_p,
                                }
                            )

    total_faults = (
        len(shorts)
        + len(opens)
        + len(swapped_ports)
        + len(conflicts)
        + len(extra_pins)
        + len(extra_nets)
    )
    details = {
        "record_count": len(records),
        "actual_net_count": named_net_count,
        "nc_feature_count": nc_counter,
        "shorts": shorts,
        "opens": opens,
        "swapped_rf_ports": swapped_ports,
        "conflicts": conflicts,
        "extra_pins": extra_pins,
        "extra_nets": extra_nets,
    }
    if total_faults > 0:
        hint = (
            "Resolve all shorts, opens, and swapped RF port nets before releasing "
            "Gerbers/ODB++ to board fabrication."
        )
        if extra_nets:
            hint += (
                " Unlisted connected nets found in IPC-D-356A ("
                + ", ".join(extra_nets[:5])
                + ("" if len(extra_nets) <= 5 else ", ...")
                + "): expected_nets must enumerate all connected named nets "
                "(including ground/power nets such as GND)."
            )
        return CheckResult(
            rule_id="checks.cam.ipc356_lvs",
            category="cam",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=float(total_faults),
            limit=0.0,
            margin=-float(total_faults),
            units="count",
            message=(
                f"Bare-board IPC-D-356A LVS HARD_VIOLATION: "
                f"shorts={len(shorts)}, opens={len(opens)}, "
                f"swapped_rf_ports={len(swapped_ports)}, conflicts={len(conflicts)}, "
                f"extra_pins={len(extra_pins)}, extra_nets={len(extra_nets)}."
            ),
            remediation_hint=hint,
            details=details,
        )
    return CheckResult(
        rule_id="checks.cam.ipc356_lvs",
        category="cam",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.PASS,
        measured=0.0,
        limit=0.0,
        margin=0.0,
        units="count",
        message=(
            f"Bare-board IPC-D-356A LVS PASS "
            f"({len(records)} records, {named_net_count} nets, "
            f"0 shorts, 0 opens, 0 swapped RF ports)."
        ),
        details=details,
    )


def _infer_bulk_eps_r(spec: StackupDfmSpec) -> float:
    """Return explicit bulk_eps_r or invert Hammerstad-Jensen microstrip eps_eff."""
    if spec.bulk_eps_r is not None:
        return float(spec.bulk_eps_r)
    u_nom = spec.trace_width_um / max(spec.substrate_height_um, 1e-6)
    q_nom = (1.0 + 12.0 / max(u_nom, 1e-6)) ** (-0.5) + (
        0.04 * (1.0 - u_nom) ** 2 if u_nom <= 1.0 else 0.0
    )
    return max(1.0, (2.0 * spec.eps_eff - 1.0 + q_nom) / (1.0 + q_nom))


def _check_stackup_dfm(spec: StackupDfmSpec) -> list[CheckResult]:
    results: list[CheckResult] = []
    sqrt_eps = math.sqrt(spec.eps_eff)
    er_bulk = _infer_bulk_eps_r(spec)
    sqrt_er_bulk = math.sqrt(er_bulk)
    lambda_g_mm = (C0_M_PER_S / (spec.f_max_hz * sqrt_eps)) * 1e3

    # 3a. Via backdrill stub resonance (uses bulk substrate eps_r, not microstrip eps_eff)
    if spec.l_stub_max_mm is not None:
        if spec.l_stub_max_mm <= 0.0:
            results.append(
                CheckResult(
                    rule_id="checks.cam.dfm.backdrill_stub",
                    category="cam",
                    tier=VerdictTier.SPEC_ASSERTION,
                    status=CheckStatus.PASS,
                    measured=None,
                    limit=spec.min_backdrill_ratio * spec.f_max_hz,
                    units="Hz",
                    message="Via backdrill stub length is 0 mm (no quarter-wave stub notch).",
                    details={"l_stub_max_mm": 0.0, "f_max_hz": spec.f_max_hz},
                )
            )
        else:
            l_stub_m = spec.l_stub_max_mm * 1e-3
            f_notch_hz = C0_M_PER_S / (4.0 * l_stub_m * sqrt_er_bulk)
            ratio = f_notch_hz / spec.f_max_hz
            ok = ratio >= spec.min_backdrill_ratio
            results.append(
                CheckResult(
                    rule_id="checks.cam.dfm.backdrill_stub",
                    category="cam",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.PASS if ok else CheckStatus.FAIL,
                    measured=f_notch_hz,
                    limit=spec.min_backdrill_ratio * spec.f_max_hz,
                    margin=f_notch_hz - spec.min_backdrill_ratio * spec.f_max_hz,
                    units="Hz",
                    message=(
                        f"Backdrill stub resonance f_notch={f_notch_hz / 1e9:.3f} GHz "
                        f"({ratio:.2f}x f_max={spec.f_max_hz / 1e9:.3f} GHz, "
                        f"req >= {spec.min_backdrill_ratio:.2f}x, bulk eps_r={er_bulk:.2f})."
                    ),
                    remediation_hint=(
                        None
                        if ok
                        else "Reduce maximum backdrill stub length l_stub_max or switch to "
                        "blind/buried microvias so f_notch >= 1.5 * f_max."
                    ),
                    details={
                        "l_stub_max_mm": spec.l_stub_max_mm,
                        "eps_eff": spec.eps_eff,
                        "bulk_eps_r_used": er_bulk,
                        "f_notch_hz": f_notch_hz,
                        "f_max_hz": spec.f_max_hz,
                        "ratio": ratio,
                        "derived": True,
                    },
                )
            )

    # 3b. Un-windowed LPI solder mask over RF lines
    if not spec.solder_mask_windowed:
        # First-order microstrip dielectric loading estimate (mask fills fringing height).
        fill_frac = min(0.25, 0.45 * (spec.mask_thickness_um / max(spec.substrate_height_um, 1.0)))
        eps_eff_masked = spec.eps_eff + fill_frac * (spec.mask_er - 1.0)
        z0_masked = spec.z0_nominal_ohm * math.sqrt(spec.eps_eff / max(eps_eff_masked, 1.0))
        delta_z0 = z0_masked - spec.z0_nominal_ohm
        # Include electric-energy participation ratio (mask_er / eps_eff_masked).
        eff_loss_tan = fill_frac * (spec.mask_er / max(eps_eff_masked, 1.0)) * spec.mask_loss_tan
        beta = (2.0 * math.pi * spec.f_max_hz / C0_M_PER_S) * math.sqrt(eps_eff_masked)
        alpha_d_np_per_m = 0.5 * beta * eff_loss_tan
        delta_il_db = alpha_d_np_per_m * 8.685889638065037 * (spec.rf_line_length_mm * 1e-3)
        ok_mask = (
            abs(delta_z0) <= spec.max_solder_mask_delta_z0_ohm
            and delta_il_db <= spec.max_solder_mask_delta_il_db
        )
        results.append(
            CheckResult(
                rule_id="checks.cam.dfm.solder_mask",
                category="cam",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.PASS if ok_mask else CheckStatus.FAIL,
                measured=abs(delta_z0),
                limit=spec.max_solder_mask_delta_z0_ohm,
                margin=spec.max_solder_mask_delta_z0_ohm - abs(delta_z0),
                units="Ohm",
                message=(
                    "Un-windowed LPI solder mask over RF line: "
                    f"Delta Z0={delta_z0:+.2f} Ohm "
                    f"(lim +/-{spec.max_solder_mask_delta_z0_ohm:.2f}), "
                    f"Delta IL={delta_il_db:.3f} dB "
                    f"(lim {spec.max_solder_mask_delta_il_db:.3f} dB)."
                ),
                remediation_hint=(
                    None
                    if ok_mask
                    else "Open solder-mask windows (solder mask relief) over high-frequency "
                    "RF traces or re-tune trace width for coated eps_eff."
                ),
                details={
                    "solder_mask_windowed": False,
                    "eps_eff_nominal": spec.eps_eff,
                    "eps_eff_masked": eps_eff_masked,
                    "z0_masked_ohm": z0_masked,
                    "delta_z0_ohm": delta_z0,
                    "delta_il_db": delta_il_db,
                    "derived": True,
                },
            )
        )
    else:
        results.append(
            CheckResult(
                rule_id="checks.cam.dfm.solder_mask",
                category="cam",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.PASS,
                measured=0.0,
                limit=spec.max_solder_mask_delta_z0_ohm,
                margin=spec.max_solder_mask_delta_z0_ohm,
                units="Ohm",
                message="Solder mask is windowed over RF traces (Delta Z0=0, Delta IL=0).",
                details={"solder_mask_windowed": True},
            )
        )

    # 3c. Trapezoidal etch sidewall (45-75 deg) + Hammerstad/Huray roughness Z0 corners
    if spec.etch_sidewall_deg is not None:
        angle = spec.etch_sidewall_deg
        angle_ok = spec.etch_sidewall_min_deg <= angle <= spec.etch_sidewall_max_deg
        # Symmetric trapezoidal etch model around nominal trace_width_um:
        # w_top = w_nom - half_dw, w_bot = w_nom + half_dw, where
        # delta_w = w_bot - w_top = 2 * t_cu / tan(angle), half_dw = t_cu / tan(angle).
        delta_w_um = 2.0 * spec.copper_thickness_um / math.tan(math.radians(angle))
        half_dw_um = 0.5 * delta_w_um
        if half_dw_um >= spec.trace_width_um:
            results.append(
                CheckResult(
                    rule_id="checks.cam.dfm.etch_roughness",
                    category="cam",
                    tier=VerdictTier.HARD_VIOLATION,
                    status=CheckStatus.FAIL,
                    measured=half_dw_um,
                    limit=spec.trace_width_um,
                    margin=spec.trace_width_um - half_dw_um,
                    units="um",
                    message=(
                        f"OVER_ETCH_OPEN: top etch loss half_dw={half_dw_um:.2f} um "
                        f">= trace_width={spec.trace_width_um:.2f} um "
                        f"(sidewall={angle:.1f} deg, Cu={spec.copper_thickness_um:.1f} um); "
                        "top trace width collapses to <= 0 um."
                    ),
                    remediation_hint=(
                        "Increase trace width, reduce copper thickness, or steepen etch "
                        "sidewall angle so half_dw = t_cu / tan(angle) < trace_width."
                    ),
                    details={
                        "reason_code": "OVER_ETCH_OPEN",
                        "etch_sidewall_deg": angle,
                        "delta_w_um": delta_w_um,
                        "half_dw_um": half_dw_um,
                        "trace_width_um": spec.trace_width_um,
                        "derived": True,
                    },
                )
            )
            w_eff_top = None
        else:
            w_eff_top = spec.trace_width_um - half_dw_um
        if w_eff_top is not None:
            w_eff_bot = spec.trace_width_um + half_dw_um
            h = spec.substrate_height_um
            u_nom = spec.trace_width_um / h
            er_inferred = er_bulk
            z0_hj_nom, _ = compute_hammerstad_jensen_microstrip_z0(u_nom, eps_r=er_inferred)
            z0_hj_top, _ = compute_hammerstad_jensen_microstrip_z0(
                w_eff_top / h, eps_r=er_inferred
            )
            z0_hj_bot, _ = compute_hammerstad_jensen_microstrip_z0(
                w_eff_bot / h, eps_r=er_inferred
            )
            z0_hi = spec.z0_nominal_ohm * (z0_hj_top / z0_hj_nom)
            z0_lo = spec.z0_nominal_ohm * (z0_hj_bot / z0_hj_nom)
            delta_z0_corner = 0.5 * (z0_hi - z0_lo)

            from rfauto_contract.bounds.analytical_bounds import (
                compute_hammerstad_roughness_factor,
                compute_skin_depth_m,
            )

            skin_depth_m = compute_skin_depth_m(spec.f_max_hz, sigma_s_per_m=SIGMA_CU_S_PER_M)
            skin_depth_um = max(skin_depth_m * 1e6, 1e-6)
            k_hammerstad = compute_hammerstad_roughness_factor(
                spec.f_max_hz, spec.foil_rq_um * 1e-6, sigma_s_per_m=SIGMA_CU_S_PER_M
            )
            if spec.huray_sphere_radius_um is not None and spec.huray_surface_ratio is not None:
                k_rough = 1.0 + spec.huray_surface_ratio / (
                    1.0
                    + skin_depth_um / spec.huray_sphere_radius_um
                    + 0.5 * (skin_depth_um / spec.huray_sphere_radius_um) ** 2
                )
                rough_model = "huray_snowball"
            else:
                k_rough = k_hammerstad
                rough_model = "hammerstad_jensen"

            ok_etch = angle_ok and (delta_z0_corner <= spec.max_z0_corner_delta_ohm)
            results.append(
                CheckResult(
                    rule_id="checks.cam.dfm.etch_roughness",
                    category="cam",
                    tier=VerdictTier.CONDITIONAL_BOUND,
                    status=CheckStatus.PASS if ok_etch else CheckStatus.FAIL,
                    measured=delta_z0_corner,
                    limit=spec.max_z0_corner_delta_ohm,
                    margin=spec.max_z0_corner_delta_ohm - delta_z0_corner,
                    units="Ohm",
                    message=(
                        f"Etch sidewall={angle:.1f} deg "
                        f"(allowed {spec.etch_sidewall_min_deg:.0f}-"
                        f"{spec.etch_sidewall_max_deg:.0f} deg), "
                        f"Z0 corner=[{z0_lo:.2f}, {z0_hi:.2f}] Ohm "
                        f"(+/-{delta_z0_corner:.2f} Ohm), "
                        f"{rough_model} K_sr={k_rough:.3f} at {spec.f_max_hz / 1e9:.2f} GHz."
                    ),
                    remediation_hint=(
                        None
                        if ok_etch
                        else "Keep trapezoidal etch sidewall within 45-75 deg, tighten copper "
                        "thickness tolerance, or specify smoother HVLP/VLP foil."
                    ),
                    details={
                        "etch_sidewall_deg": angle,
                        "angle_in_range": angle_ok,
                        "delta_w_um": delta_w_um,
                        "z0_corner_min_ohm": z0_lo,
                        "z0_corner_max_ohm": z0_hi,
                        "delta_z0_corner_ohm": delta_z0_corner,
                        "skin_depth_um": skin_depth_um,
                        "roughness_model": rough_model,
                        "roughness_factor_k": k_rough,
                        "derived": True,
                    },
                )
            )

    # 3d. Ground via-fence pitch <= lambda_g(f_max) / 8 & reference-plane split guard
    if spec.via_fence_pitch_mm is not None or spec.ref_plane_splits_crossed > 0:
        max_pitch_mm = lambda_g_mm * spec.max_via_fence_lambda_frac
        pitch_ok = (
            True
            if spec.via_fence_pitch_mm is None
            else (spec.via_fence_pitch_mm <= max_pitch_mm)
        )
        split_ok = spec.ref_plane_splits_crossed == 0
        ok_fence = pitch_ok and split_ok
        msgs: list[str] = []
        if spec.via_fence_pitch_mm is not None:
            msgs.append(
                f"via-fence pitch={spec.via_fence_pitch_mm:.3f} mm "
                f"(lim <= lambda_g/{1.0 / spec.max_via_fence_lambda_frac:.0f}="
                f"{max_pitch_mm:.3f} mm)"
            )
        if spec.ref_plane_splits_crossed > 0:
            msgs.append(
                f"ref_plane_splits_crossed={spec.ref_plane_splits_crossed} (must be 0)"
            )
        split_only = spec.via_fence_pitch_mm is None and spec.ref_plane_splits_crossed > 0
        results.append(
            CheckResult(
                rule_id="checks.cam.dfm.via_fence_and_ref_plane",
                category="cam",
                tier=VerdictTier.CONDITIONAL_BOUND,
                status=CheckStatus.PASS if ok_fence else CheckStatus.FAIL,
                measured=(
                    float(spec.ref_plane_splits_crossed)
                    if split_only
                    else spec.via_fence_pitch_mm
                ),
                limit=0.0 if split_only else max_pitch_mm,
                margin=(
                    max_pitch_mm - spec.via_fence_pitch_mm
                    if spec.via_fence_pitch_mm is not None
                    else -float(spec.ref_plane_splits_crossed)
                ),
                units="splits" if split_only else "mm",
                message="Via-fence & reference-plane check: " + "; ".join(msgs) + ".",
                remediation_hint=(
                    None
                    if ok_fence
                    else "Tighten ground via-fence pitch to <= lambda_g(f_max)/8 and route "
                    "RF traces continuously over an unbroken reference ground plane."
                ),
                details={
                    "lambda_g_mm": lambda_g_mm,
                    "max_pitch_mm": max_pitch_mm,
                    "via_fence_pitch_mm": spec.via_fence_pitch_mm,
                    "ref_plane_splits_crossed": spec.ref_plane_splits_crossed,
                    "derived": True,
                },
            )
        )

    return results


def _check_cad_cam_snp_arbitration(
    cad_net: NetworkData,
    cam_net: NetworkData,
    thresholds: SnpArbitrationThresholds,
) -> CheckResult:
    if cad_net.n_ports != cam_net.n_ports:
        return CheckResult(
            rule_id="checks.cam.snp_arbitration",
            category="cam",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            message=(
                f"CAD vs CAM port-count mismatch: CAD={cad_net.n_ports} vs CAM={cam_net.n_ports}."
            ),
            details={"cad_ports": cad_net.n_ports, "cam_ports": cam_net.n_ports},
        )
    if not (cad_net.is_finite and cam_net.is_finite):
        return CheckResult(
            rule_id="checks.cam.snp_arbitration",
            category="cam",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            message=(
                "CAD vs CAM arbitration HARD_VIOLATION: non-finite values detected "
                f"(cad_finite={cad_net.is_finite}, cam_finite={cam_net.is_finite})."
            ),
            details={
                "cad_is_finite": cad_net.is_finite,
                "cam_is_finite": cam_net.is_finite,
                "reason_code": "SNP_NON_FINITE",
            },
        )
    if not (cad_net.is_freq_strictly_ascending and cam_net.is_freq_strictly_ascending):
        return CheckResult(
            rule_id="checks.cam.snp_arbitration",
            category="cam",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.OUT_OF_SCOPE,
            message=(
                "Abstained: CAD and CAM Touchstone files must have strictly ascending "
                "frequencies."
            ),
            details={
                "cad_ascending": cad_net.is_freq_strictly_ascending,
                "cam_ascending": cam_net.is_freq_strictly_ascending,
                "reason_code": "SNP_NON_ASCENDING_FREQ",
            },
        )
    cad_ren = renormalize_network(cad_net, z_ref=thresholds.z_ref_ohm)
    cam_ren = renormalize_network(cam_net, z_ref=thresholds.z_ref_ohm)

    only_in_cad = 0
    only_in_cam = 0
    if (
        cad_ren.n_freqs == cam_ren.n_freqs
        and np.allclose(cad_ren.freq_hz, cam_ren.freq_hz, rtol=1e-9, atol=1.0)
    ):
        s_cam_cmp = cam_ren.s
        cad_s_cmp = cad_ren.s
        f_cmp = cad_ren.freq_hz
        interpolated = False
    else:
        f_lo = max(float(cad_ren.freq_hz[0]), float(cam_ren.freq_hz[0]))
        f_hi = min(float(cad_ren.freq_hz[-1]), float(cam_ren.freq_hz[-1]))
        if f_hi <= f_lo:
            return CheckResult(
                rule_id="checks.cam.snp_arbitration",
                category="cam",
                tier=VerdictTier.HARD_VIOLATION,
                status=CheckStatus.FAIL,
                message="CAD and CAM Touchstone frequency bands do not overlap.",
                details={
                    "cad_band_hz": [float(cad_ren.freq_hz[0]), float(cad_ren.freq_hz[-1])],
                    "cam_band_hz": [float(cam_ren.freq_hz[0]), float(cam_ren.freq_hz[-1])],
                },
            )
        f_cmp, only_in_cad, only_in_cam = _build_symmetric_overlap_grid(
            cad_ren.freq_hz, cam_ren.freq_hz, f_lo, f_hi
        )
        cad_s_cmp = np.empty((f_cmp.size, cad_ren.n_ports, cad_ren.n_ports), dtype=np.complex128)
        s_cam_cmp = np.empty((f_cmp.size, cad_ren.n_ports, cad_ren.n_ports), dtype=np.complex128)
        for i in range(cad_ren.n_ports):
            for j in range(cad_ren.n_ports):
                c_re = np.interp(f_cmp, cad_ren.freq_hz, cad_ren.s[:, i, j].real)
                c_im = np.interp(f_cmp, cad_ren.freq_hz, cad_ren.s[:, i, j].imag)
                cad_s_cmp[:, i, j] = c_re + 1j * c_im
                m_re = np.interp(f_cmp, cam_ren.freq_hz, cam_ren.s[:, i, j].real)
                m_im = np.interp(f_cmp, cam_ren.freq_hz, cam_ren.s[:, i, j].imag)
                s_cam_cmp[:, i, j] = m_re + 1j * m_im
        interpolated = True

    diff = np.abs(s_cam_cmp - cad_s_cmp)
    max_delta_s = float(np.max(diff))
    worst_idx = int(np.unravel_index(int(np.argmax(diff)), diff.shape)[0])
    worst_freq_hz = float(f_cmp[worst_idx])

    mag_diff = float(np.max(np.abs(np.abs(s_cam_cmp) - np.abs(cad_s_cmp))))
    phase_offset_suspected = False
    est_delays_ps: list[float] | None = None
    est_polarity: list[int] | None = None
    remediation_hint: str | None = None

    def _diagnose_phase_hint() -> None:
        nonlocal phase_offset_suspected, est_delays_ps, est_polarity, remediation_hint
        if f_cmp.size >= 3 and max_delta_s > thresholds.max_delta_s_abs:
            denom = max(float(np.linalg.norm(cad_s_cmp)), float(np.linalg.norm(s_cam_cmp)), 1e-9)
            raw_rms = float(np.linalg.norm(cad_s_cmp - s_cam_cmp) / denom)
            _, delays_s, pol, aligned_rms = _calibrate_port_offsets_and_polarity(
                f_cmp,
                cad_s_cmp,
                s_cam_cmp,
                max_delay_s=50e-12,
                allow_polarity_flip=True,
            )
            est_delays_ps = [round(d * 1e12, 4) for d in delays_s]
            est_polarity = [int(p) for p in pol]
            pol_flipped = any(p != 1 for p in pol)
            delay_nonzero = any(abs(d) > 1e-13 for d in delays_s)
            mag_much_smaller = mag_diff <= max(thresholds.max_delta_s_abs, 0.25 * max_delta_s)
            rms_improved = raw_rms > 0.0 and aligned_rms < 0.5 * raw_rms
            if mag_much_smaller or rms_improved or pol_flipped:
                phase_offset_suspected = True
                extra = []
                if delay_nonzero:
                    extra.append(f"est_delays_ps={est_delays_ps}")
                if pol_flipped:
                    extra.append(f"est_port_polarity={est_polarity}")
                suffix = f" ({', '.join(extra)})" if extra else ""
                remediation_hint = (
                    f"Large complex |S_CAM-S_CAD|={max_delta_s:.4g} vs smaller magnitude delta "
                    f"{mag_diff:.4g} indicates a likely phase/reference-plane or port-polarity "
                    f"offset{suffix}. Verify CAD and CAM .sNp files share the same port "
                    "reference plane (not mixing de-embedded vs fixtured files) before signoff."
                )
        if remediation_hint is None:
            remediation_hint = (
                "Inspect CAD vs CAM geometry, dielectric stackup, port reference planes, "
                "and de-embedding state to reconcile S-parameter and TDR discrepancies."
            )

    details: dict[str, Any] = {
        "max_delta_s_abs": max_delta_s,
        "max_delta_s_db": 20.0 * math.log10(max(max_delta_s, 1e-15)),
        "max_mag_delta_abs": mag_diff,
        "worst_freq_hz": worst_freq_hz,
        "overlap_grid_points": int(f_cmp.size),
        "only_in_cad_count": int(only_in_cad),
        "only_in_cam_count": int(only_in_cam),
        "interpolated": interpolated,
    }
    align_order = infer_port_alignment(cad_net, cam_net)
    perm_suspected = bool(
        align_order is not None and align_order != list(range(1, cad_net.n_ports + 1))
    )
    perm_note = ""
    if perm_suspected and align_order is not None:
        details["port_permutation_suspected"] = True
        details["suggested_port_map"] = align_order
        details["port_names_cad"] = list(cad_net.port_names)
        details["port_names_cam"] = list(cam_net.port_names)
        perm_note = (
            f" PORT_PERMUTATION_SUSPECTED: port_names align with "
            f"--port-map {','.join(str(p) for p in align_order)}."
        )
    if cad_ren.n_freqs < 4 or cam_ren.n_freqs < 4:
        tdr_reason = "TDR requires at least 4 frequency samples"
        details["max_tdr_delta_z0_ohm"] = None
        details["tdr_status"] = "OUT_OF_SCOPE"
        details["tdr_reason"] = tdr_reason
        s_exceeded = max_delta_s > thresholds.max_delta_s_abs
        if s_exceeded:
            _diagnose_phase_hint()
            details["phase_offset_suspected"] = phase_offset_suspected
            if est_delays_ps is not None:
                details["estimated_port_delays_ps"] = est_delays_ps
            if est_polarity is not None:
                details["estimated_port_polarity"] = est_polarity
        return CheckResult(
            rule_id="checks.cam.snp_arbitration",
            category="cam",
            tier=VerdictTier.CONDITIONAL_BOUND,
            status=CheckStatus.FAIL if s_exceeded else CheckStatus.OUT_OF_SCOPE,
            measured=max_delta_s,
            limit=thresholds.max_delta_s_abs,
            margin=thresholds.max_delta_s_abs - max_delta_s,
            units="abs",
            worst_freq_hz=worst_freq_hz,
            remediation_hint=(
                (remediation_hint + perm_note) if s_exceeded and remediation_hint else (
                    perm_note.strip() if perm_suspected else None
                )
            ),
            message=(
                f"CAD vs CAM .s{cad_ren.n_ports}p arbitration: "
                f"max|S_CAM-S_CAD|={max_delta_s:.4g} "
                f"(lim {thresholds.max_delta_s_abs:.4g}); "
                f"TDR OUT_OF_SCOPE ({tdr_reason}).{perm_note}"
            ),
            details=details,
        )

    max_tdr_delta_z0 = _compute_max_tdr_delta_z0(cad_ren, cam_ren, thresholds.z_ref_ohm)
    tdr_ok = max_tdr_delta_z0 <= thresholds.max_tdr_delta_z0_ohm
    ok = max_delta_s <= thresholds.max_delta_s_abs and tdr_ok
    if not ok:
        _diagnose_phase_hint()
        details["phase_offset_suspected"] = phase_offset_suspected
        if est_delays_ps is not None:
            details["estimated_port_delays_ps"] = est_delays_ps
        if est_polarity is not None:
            details["estimated_port_polarity"] = est_polarity
    details["max_tdr_delta_z0_ohm"] = max_tdr_delta_z0
    details["tdr_status"] = "PASS" if tdr_ok else "FAIL"
    eff_hint: str | None
    if not ok:
        eff_hint = (remediation_hint or "") + perm_note if perm_note else remediation_hint
    elif perm_suspected:
        eff_hint = perm_note.strip()
    else:
        eff_hint = None
    return CheckResult(
        rule_id="checks.cam.snp_arbitration",
        category="cam",
        tier=VerdictTier.CONDITIONAL_BOUND,
        status=CheckStatus.PASS if ok else CheckStatus.FAIL,
        measured=max_delta_s,
        limit=thresholds.max_delta_s_abs,
        margin=thresholds.max_delta_s_abs - max_delta_s,
        units="abs",
        worst_freq_hz=worst_freq_hz,
        remediation_hint=eff_hint,
        message=(
            f"CAD vs CAM .s{cad_ren.n_ports}p arbitration: "
            f"max|S_CAM-S_CAD|={max_delta_s:.4g} "
            f"(lim {thresholds.max_delta_s_abs:.4g}), "
            f"TDR max|Delta Z0|={max_tdr_delta_z0:.2f} Ohm "
            f"(lim {thresholds.max_tdr_delta_z0_ohm:.2f} Ohm).{perm_note}"
        ),
        details=details,
    )


def _compute_max_tdr_delta_z0(
    cad_net: NetworkData, cam_net: NetworkData, z_ref_ohm: float
) -> float:
    ports = list(range(1, cad_net.n_ports + 1))
    cad_tdrs = compute_tdr_profiles_batch(cad_net, ports=ports, z_ref=z_ref_ohm)
    cam_tdrs = compute_tdr_profiles_batch(cam_net, ports=ports, z_ref=z_ref_ohm)
    max_dz = 0.0
    for c_prof, m_prof in zip(cad_tdrs, cam_tdrs, strict=True):
        t_c = c_prof.time_s
        z_c = c_prof.z_ohm
        t_m = m_prof.time_s
        z_m = m_prof.z_ohm
        t_end = min(0.85 * float(t_c[-1]), 0.85 * float(t_m[-1]))
        t_c_in = t_c[(t_c >= 0.0) & (t_c <= t_end)]
        t_m_in = t_m[(t_m >= 0.0) & (t_m <= t_end)]
        if t_c_in.size == 0 and t_m_in.size == 0:
            continue
        t_win = np.unique(np.concatenate([t_c_in, t_m_in]))
        z_c_win = np.interp(t_win, t_c, z_c)
        z_m_win = np.interp(t_win, t_m, z_m)
        dz = float(np.max(np.abs(z_m_win - z_c_win)))
        if dz > max_dz:
            max_dz = dz
    return max_dz


def _check_helm_dc_lvs(
    dc_lvs: dict[str, Any],
    *,
    source_label: str | None = None,
) -> CheckResult:
    def _count(val: Any) -> int:
        if val is None:
            return 0
        if isinstance(val, bool):
            return 1 if val else 0
        if isinstance(val, (int, float)):
            return int(val)
        if isinstance(val, (list, tuple, set, dict)):
            return len(val)
        return 0

    n_shorts = _count(dc_lvs.get("shorts"))
    n_opens = _count(dc_lvs.get("opens"))
    n_swaps = _count(dc_lvs.get("port_swaps"))
    passed_flag = dc_lvs.get("passed")
    total_faults = n_shorts + n_opens + n_swaps
    details: dict[str, Any] = {
        "shorts": dc_lvs.get("shorts", 0),
        "opens": dc_lvs.get("opens", 0),
        "port_swaps": dc_lvs.get("port_swaps", 0),
        "passed": passed_flag,
        "source": "helm_cam_equiv",
    }
    if source_label:
        details["source_label"] = source_label

    if total_faults > 0 or passed_flag is False:
        return CheckResult(
            rule_id="checks.cam.helm_dc_lvs",
            category="cam",
            tier=VerdictTier.HARD_VIOLATION,
            status=CheckStatus.FAIL,
            measured=float(total_faults),
            limit=0.0,
            margin=-float(max(total_faults, 1)),
            units="count",
            message=(
                f"Helm DC-LVS HARD_VIOLATION: shorts={n_shorts}, opens={n_opens}, "
                f"port_swaps={n_swaps}, passed={passed_flag}."
            ),
            remediation_hint=(
                "Resolve all DC-LVS shorts, opens, and swapped RF ports reported by "
                "rfauto-helm cam-equiv before fabrication release."
            ),
            details=details,
        )
    if passed_flag is True or any(
        k in dc_lvs for k in ("shorts", "opens", "port_swaps")
    ):
        return CheckResult(
            rule_id="checks.cam.helm_dc_lvs",
            category="cam",
            tier=VerdictTier.SPEC_ASSERTION,
            status=CheckStatus.PASS,
            measured=0.0,
            limit=0.0,
            margin=0.0,
            units="count",
            message="Helm DC-LVS PASS (0 shorts, 0 opens, 0 port swaps).",
            details=details,
        )
    return CheckResult(
        rule_id="checks.cam.helm_dc_lvs",
        category="cam",
        tier=VerdictTier.SPEC_ASSERTION,
        status=CheckStatus.OUT_OF_SCOPE,
        message="Helm DC-LVS payload contains no connectivity verdict fields.",
        details=details,
    )


def evaluate_cam_signoff(
    manifest: CamSignoffManifest,
    *,
    ipc356_path: str | Path | None = None,
    cad_snp_path: str | Path | None = None,
    cam_snp_path: str | Path | None = None,
    cam_equiv_docs: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run all configured read-only CAM signoff sub-checks and return JSON-safe report."""
    results: list[CheckResult] = []

    if manifest.geometric_equiv is not None:
        results.append(_check_geometric_equiv(manifest.geometric_equiv))

    for idx, eq_doc in enumerate(cam_equiv_docs or ()):
        geom_spec, dc_lvs = convert_helm_cam_equiv(eq_doc)
        label = str(eq_doc.get("design_name") or eq_doc.get("name") or f"cam_equiv_{idx}")
        r_geom = _check_geometric_equiv(geom_spec)
        r_geom.details["source"] = "helm_cam_equiv"
        r_geom.details["source_label"] = label
        results.append(r_geom)
        if dc_lvs is not None:
            results.append(_check_helm_dc_lvs(dc_lvs, source_label=label))

    ipc_records: list[Ipc356Record] | None = None
    if ipc356_path is not None:
        try:
            ipc_text = read_text_auto(Path(ipc356_path))
        except UnicodeDecodeError as exc:
            raise ValueError(f"Failed to decode IPC-D-356A file {ipc356_path}: {exc}") from exc
        ipc_records = parse_ipc356_d356(ipc_text)
        results.append(_check_ipc356_lvs(ipc_records, manifest.lvs))

    if manifest.stackup_dfm is not None:
        results.extend(_check_stackup_dfm(manifest.stackup_dfm))

    if (cad_snp_path is None) != (cam_snp_path is None):
        raise ValueError("Provide both cad_snp_path and cam_snp_path, or omit both.")
    cad_net: NetworkData | None = None
    cam_net: NetworkData | None = None
    if cad_snp_path is not None and cam_snp_path is not None:
        try:
            cad_net = load_touchstone(cad_snp_path)
            cam_net = load_touchstone(cam_snp_path)
        except TouchstoneLoadError as exc:
            raise ValueError(str(exc)) from exc
        results.append(
            _check_cad_cam_snp_arbitration(cad_net, cam_net, manifest.snp_thresholds)
        )

    sub_board_summaries: list[dict[str, Any]] = []
    if manifest.sub_boards:
        for sb in manifest.sub_boards:
            sb_results: list[CheckResult] = []
            if sb.geometric_equiv is not None:
                r_sb_g = _check_geometric_equiv(sb.geometric_equiv)
                r_sb_g.details["sub_board"] = sb.name
                sb_results.append(r_sb_g)
            if sb.stackup_dfm is not None:
                for r_sb_d in _check_stackup_dfm(sb.stackup_dfm):
                    r_sb_d.details["sub_board"] = sb.name
                    sb_results.append(r_sb_d)
            if sb.lvs is not None:
                if ipc_records is not None:
                    r_sb_lvs = _check_ipc356_lvs(ipc_records, sb.lvs)
                    r_sb_lvs.details["sub_board"] = sb.name
                    sb_results.append(r_sb_lvs)
                else:
                    sb_results.append(
                        CheckResult(
                            rule_id="checks.cam.lvs",
                            category="cam",
                            tier=VerdictTier.SPEC_ASSERTION,
                            status=CheckStatus.OUT_OF_SCOPE,
                            message=(
                                f"Sub-board {sb.name!r} specifies LVS expectations, "
                                "but no IPC-D-356A netlist was supplied."
                            ),
                            details={"sub_board": sb.name},
                        )
                    )
            if sb.snp_thresholds is not None:
                if cad_net is not None and cam_net is not None:
                    r_sb_snp = _check_cad_cam_snp_arbitration(cad_net, cam_net, sb.snp_thresholds)
                    r_sb_snp.details["sub_board"] = sb.name
                    sb_results.append(r_sb_snp)
                else:
                    sb_results.append(
                        CheckResult(
                            rule_id="checks.cam.snp_arbitration",
                            category="cam",
                            tier=VerdictTier.CONDITIONAL_BOUND,
                            status=CheckStatus.OUT_OF_SCOPE,
                            message=(
                                f"Sub-board {sb.name!r} specifies snp_thresholds, "
                                "but no CAD/CAM Touchstone pair was supplied."
                            ),
                            details={"sub_board": sb.name},
                        )
                    )
            results.extend(sb_results)
            sb_hard = any(
                r.status == CheckStatus.FAIL and r.tier == VerdictTier.HARD_VIOLATION
                for r in sb_results
            )
            sb_fail = any(r.status == CheckStatus.FAIL for r in sb_results)
            sb_pass = any(r.status == CheckStatus.PASS for r in sb_results)
            sub_board_summaries.append(
                {
                    "name": sb.name,
                    "status": (
                        "HARD_VIOLATION"
                        if sb_hard
                        else ("FAIL" if sb_fail else ("PASS" if sb_pass else "OUT_OF_SCOPE"))
                    ),
                    "passed_count": sum(1 for r in sb_results if r.status == CheckStatus.PASS),
                    "failed_count": sum(1 for r in sb_results if r.status == CheckStatus.FAIL),
                }
            )

    if not results:
        results.append(
            CheckResult(
                rule_id="checks.cam.summary",
                category="cam",
                tier=VerdictTier.SPEC_ASSERTION,
                status=CheckStatus.OUT_OF_SCOPE,
                message="No CAM signoff sub-checks supplied in manifest or CLI options.",
            )
        )

    has_hard = any(
        r.status == CheckStatus.FAIL and r.tier == VerdictTier.HARD_VIOLATION
        for r in results
    )
    has_fail = any(r.status == CheckStatus.FAIL for r in results)
    has_pass = any(r.status == CheckStatus.PASS for r in results)

    if has_hard:
        overall = "HARD_VIOLATION"
        exit_code = 2
    elif has_fail:
        overall = "FAIL"
        exit_code = 1
    elif has_pass:
        overall = "PASS"
        exit_code = 0
    else:
        overall = "OUT_OF_SCOPE"
        exit_code = 0

    report: dict[str, Any] = {
        "schema_version": manifest.schema_version,
        "design_name": manifest.design_name,
        "overall_status": overall,
        "exit_code": exit_code,
        "passed_count": sum(1 for r in results if r.status == CheckStatus.PASS),
        "failed_count": sum(1 for r in results if r.status == CheckStatus.FAIL),
        "out_of_scope_count": sum(1 for r in results if r.status == CheckStatus.OUT_OF_SCOPE),
        "results": [r.model_dump(mode="json") for r in results],
    }
    if sub_board_summaries:
        report["sub_boards"] = sub_board_summaries
    return report
