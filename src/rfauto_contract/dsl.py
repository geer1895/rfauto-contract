"""Python Fluent DSL for building, verifying, and exporting rf-contract specs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml

from rfauto_contract.core.enums import ComparisonOp, DeviceTopology
from rfauto_contract.core.models import (
    ArbitrationConfig,
    ArtifactsSpec,
    ContractReport,
    ContractSpec,
    CornersConfig,
    DeviceCapabilities,
    ForensicsConfig,
    NetworkData,
    SpecRuleConfig,
)
from rfauto_contract.engine.runner import ContractRunner
from rfauto_contract.io.touchstone import from_skrf_network, load_touchstone


def _coerce_network_with_mask(
    obj: NetworkData | Path | str | Any | None,
) -> tuple[NetworkData | None, Any]:
    if obj is None:
        return None, None
    if isinstance(obj, NetworkData):
        return obj, None
    if isinstance(obj, (str, Path)):
        return load_touchstone(obj), None
    # Support duck-typed rfauto SolveReceipt / SParamData and skrf.Network without hard imports.
    if hasattr(obj, "s_params") or (
        hasattr(obj, "freqs_hz") and hasattr(obj, "s_matrix") and hasattr(obj, "port_z")
    ):
        from rfauto_contract.plugins.rfauto import network_from_rfauto

        return network_from_rfauto(obj)
    if hasattr(obj, "f") and hasattr(obj, "s") and hasattr(obj, "z0"):
        return from_skrf_network(obj), None
    raise TypeError(
        "Expected NetworkData, SolveReceipt, SParamData, skrf.Network, Path, str, or None; "
        f"got {type(obj).__name__}"
    )


def _coerce_network(obj: NetworkData | Path | str | Any | None) -> NetworkData | None:
    net, _ = _coerce_network_with_mask(obj)
    return net


class Contract:
    """Chainable Python API for defining RF contracts, verifying networks, and exporting YAML."""

    def __init__(self, name: str, *, description: str | None = None) -> None:
        self._name = name
        self._description = description
        self._device = DeviceCapabilities(
            passive=True,
            reciprocal=True,
            linear_small_signal=True,
            num_ports=2,
            topology_class=DeviceTopology.GENERIC,
        )
        self._bounds: dict[str, dict[str, Any]] = {}
        self._specs: list[SpecRuleConfig] = []
        self._forensics = ForensicsConfig()
        self._corners: CornersConfig | None = None
        self._arbitration: ArbitrationConfig | None = None
        self._artifacts = ArtifactsSpec()

    def passive(
        self,
        num_ports: int = 2,
        *,
        reciprocal: bool = True,
        topology: DeviceTopology = DeviceTopology.GENERIC,
        artifact_origin: Literal["em_simulation", "vna_measurement"] = "em_simulation",
        differential_pairs: list[tuple[int, int]] | None = None,
    ) -> Contract:
        """Configure a passive device contract."""
        self._device = DeviceCapabilities(
            passive=True,
            reciprocal=reciprocal,
            linear_small_signal=True,
            num_ports=num_ports,
            topology_class=topology,
            artifact_origin=artifact_origin,
            differential_pairs=differential_pairs,
        )
        return self

    def active(
        self,
        num_ports: int = 2,
        *,
        linear_small_signal: bool = True,
        topology: DeviceTopology = DeviceTopology.LNA,
        artifact_origin: Literal["em_simulation", "vna_measurement"] = "em_simulation",
    ) -> Contract:
        """Configure an active (non-passive, non-reciprocal) device contract."""
        self._device = DeviceCapabilities(
            passive=False,
            reciprocal=False,
            linear_small_signal=linear_small_signal,
            num_ports=num_ports,
            topology_class=topology,
            artifact_origin=artifact_origin,
        )
        self._forensics = self._forensics.model_copy(
            update={"check_passivity": False, "check_reciprocity": False}
        )
        return self

    def bound(self, rule_key: str, **params: Any) -> Contract:
        """Add or update a pre-flight RF-Bounds rule configuration."""
        self._bounds[rule_key] = dict(params)
        return self

    def expect_s_db(
        self,
        rule_id: str,
        port_out: int,
        port_in: int,
        band: tuple[str | float, str | float],
        op: ComparisonOp | str,
        limit: str | float,
        *,
        description: str | None = None,
    ) -> Contract:
        """Add a scalar S_ij dB mask assertion."""
        return self.expect_metric(
            rule_id,
            "s_db",
            band,
            op,
            limit,
            port_out=port_out,
            port_in=port_in,
            description=description,
        )

    def expect_vswr(
        self,
        rule_id: str,
        port: int,
        band: tuple[str | float, str | float],
        max_vswr: float | str,
    ) -> Contract:
        """Add a port VSWR upper-bound assertion."""
        return self.expect_metric(
            rule_id, "vswr", band, ComparisonOp.LE, max_vswr, port_out=port, port_in=port
        )

    def expect_metric(
        self,
        rule_id: str,
        metric: str,
        band: tuple[str | float, str | float],
        op: ComparisonOp | str,
        limit: str | float,
        *,
        port_out: int | None = None,
        port_in: int | None = None,
        description: str | None = None,
    ) -> Contract:
        """Add any declarative frequency-band assertion supported by mask_assertions."""
        comp = op if isinstance(op, ComparisonOp) else ComparisonOp(op)
        self._specs.append(
            SpecRuleConfig(
                id=rule_id,
                description=description,
                metric=metric,
                port_out=port_out,
                port_in=port_in,
                band=band,
                op=comp,
                limit=limit,
            )
        )
        return self

    def with_forensics(self, **kwargs: Any) -> Contract:
        """Override forensics settings (passivity, causality_mode, undersampling, etc.)."""
        self._forensics = ForensicsConfig.model_validate(
            {**self._forensics.model_dump(), **kwargs}
        )
        return self

    def with_corners(self, min_yield: float = 1.0, paths: list[str] | None = None) -> Contract:
        """Configure process-corner yield requirement."""
        self._corners = CornersConfig(min_yield=min_yield)
        if paths is not None:
            self._artifacts = self._artifacts.model_copy(update={"corners": list(paths)})
        return self

    def with_arbitration(self, **kwargs: Any) -> Contract:
        """Enable and configure dual-solver arbitration."""
        self._arbitration = ArbitrationConfig.model_validate({"enabled": True, **kwargs})
        return self

    def artifacts(
        self,
        *,
        nominal: str | None = None,
        secondary_solver: str | None = None,
        corners: list[str] | None = None,
    ) -> Contract:
        """Set relative artifact paths for YAML export."""
        self._artifacts = ArtifactsSpec(
            nominal=nominal,
            secondary_solver=secondary_solver,
            corners=list(corners) if corners is not None else [],
        )
        return self

    def build(self) -> ContractSpec:
        """Validate and return the immutable Pydantic ContractSpec."""
        return ContractSpec(
            schema_version="0.1",
            name=self._name,
            description=self._description,
            device=self._device,
            artifacts=self._artifacts,
            bounds=self._bounds,
            specs=self._specs,
            forensics=self._forensics,
            corners=self._corners,
            arbitration=self._arbitration,
        )

    def to_yaml(self) -> str:
        """Serialize the contract into canonical rf-contract.yaml text."""
        data = self.build().model_dump(mode="json", exclude_none=True)
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)

    def save(self, path: str | Path) -> Path:
        """Write contract YAML to disk and return resolved path."""
        target = Path(path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_yaml(), encoding="utf-8")
        return target

    def verify(
        self,
        nominal: NetworkData | Path | str | Any | None = None,
        *,
        secondary: NetworkData | Path | str | Any | None = None,
        corners: list[NetworkData | Path | str | Any] | None = None,
        bounds_only: bool = False,
        base_dir: Path | None = None,
        accuracy_cert: Mapping[str, Any] | str | Path | None = None,
    ) -> ContractReport:
        """Execute full verification against NetworkData, skrf.Network, or Touchstone paths."""
        spec = self.build()
        nom_net, nom_mask = _coerce_network_with_mask(nominal)
        sec_net = _coerce_network(secondary)
        corner_nets = (
            [n for item in corners if (n := _coerce_network(item)) is not None]
            if corners is not None
            else None
        )
        return ContractRunner().run_in_memory(
            spec,
            base_dir=base_dir,
            nominal=nom_net,
            secondary=sec_net,
            corners=corner_nets,
            bounds_only=bounds_only,
            measured_mask=nom_mask,
            accuracy_cert=accuracy_cert,
        )
