"""Lazy entry-point-backed FormatReaderRegistry with unified extension dispatch."""

from __future__ import annotations

import importlib
import importlib.metadata
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rfauto_contract.core.protocols import PluginDescriptor
from rfauto_contract.core.text_io import read_text_auto

ENTRY_POINT_GROUP = "rfauto_contract.formats"

ReaderFn = Callable[..., Any]


@dataclass(frozen=True, slots=True)
class FormatReaderSpec:
    """Metadata + lazy loader descriptor for a read-only RF file-format reader."""

    format_id: str
    extensions: tuple[str, ...]
    pattern: str | None
    module_name: str
    loader_name: str
    description: str
    reader: ReaderFn | None = None

    def matches(self, path: str | Path) -> bool:
        """Return True if path matches this reader's compound/simple extension or regex."""
        name = Path(path).name.lower()
        for ext in self.extensions:
            if name.endswith(ext.lower()):
                return True
        if self.pattern is not None:
            suffix = Path(name).suffix.lower()
            if re.fullmatch(self.pattern, suffix):
                return True
        return False

    def load_reader(self) -> ReaderFn:
        if self.reader is not None:
            return self.reader
        mod = importlib.import_module(self.module_name)
        fn: Any = getattr(mod, self.loader_name)
        return fn  # type: ignore[no-any-return]


def _read_ipc356_file(path: str | Path) -> Any:
    """Read an IPC-D-356A netlist file read-only via parse_ipc356_d356."""
    from rfauto_contract.checks.cam_signoff import parse_ipc356_d356

    return parse_ipc356_d356(read_text_auto(Path(path)))


_BUILTIN_FORMAT_SPECS: tuple[FormatReaderSpec, ...] = (
    FormatReaderSpec(
        format_id="rfpack",
        extensions=(".rfpack.zip",),
        pattern=None,
        module_name="rfauto_contract.io.rfpack",
        loader_name="load_rfpack",
        description="Neutral RFAuto .rfpack.zip verification bundle (checked before generic .zip).",
    ),
    FormatReaderSpec(
        format_id="touchstone",
        extensions=(".ts",),
        pattern=r"\.s\d+p",
        module_name="rfauto_contract.io.touchstone",
        loader_name="load_touchstone",
        description="Touchstone v1.x / v2.0 / v2.1 mixed-mode S-parameters & noise (.sNp, .ts).",
    ),
    FormatReaderSpec(
        format_id="citifile",
        extensions=(".cti", ".citi"),
        pattern=None,
        module_name="rfauto_contract.io.citifile",
        loader_name="load_citifile",
        description="Keysight/Agilent CITIfile S-parameter dataset (.cti, .citi).",
    ),
    FormatReaderSpec(
        format_id="mdif",
        extensions=(".mdf", ".mdif"),
        pattern=None,
        module_name="rfauto_contract.io.mdif",
        loader_name="load_mdif",
        description="Generalized MDIF sweep dataset (.mdf, .mdif).",
    ),
    FormatReaderSpec(
        format_id="xnp",
        extensions=(".xnp",),
        pattern=None,
        module_name="rfauto_contract.checks.large_signal_forensics",
        loader_name="parse_xnp_file",
        description="Raw large-signal X-parameter file (.xnp).",
    ),
    FormatReaderSpec(
        format_id="load_pull",
        extensions=(".lp",),
        pattern=None,
        module_name="rfauto_contract.checks.large_signal_forensics",
        loader_name="parse_load_pull_file",
        description="Large-signal Load-Pull contour/table file (.lp).",
    ),
    FormatReaderSpec(
        format_id="ipc356",
        extensions=(".d356", ".ipc"),
        pattern=None,
        module_name="rfauto_contract.io.registry",
        loader_name="_read_ipc356_file",
        description="IPC-D-356A bare-board netlist test records (.d356, .ipc).",
        reader=_read_ipc356_file,
    ),
    FormatReaderSpec(
        format_id="spice_subckt",
        extensions=(".subckt", ".sp", ".ckt"),
        pattern=None,
        module_name="rfauto_contract.checks.si_pi_channel",
        loader_name="parse_spice_subckt_to_network",
        description="SPICE LAPLACE / passive Foster RLGC subcircuit (.subckt, .sp, .ckt).",
    ),
)


def _coerce_format_specs(loaded: Any) -> list[FormatReaderSpec]:
    target = loaded() if callable(loaded) else loaded
    if isinstance(target, FormatReaderSpec):
        return [target]
    if isinstance(target, Iterable) and not isinstance(target, (str, bytes, dict)):
        out: list[FormatReaderSpec] = []
        for item in target:
            if not isinstance(item, FormatReaderSpec):
                raise TypeError(f"Unsupported format reader plugin entry item: {item!r}")
            out.append(item)
        if not out:
            raise TypeError(f"Empty format reader plugin entry iterable: {loaded!r}")
        return out
    raise TypeError(f"Unsupported format reader plugin entry: {loaded!r}")


class FormatReaderRegistry:
    """Extensible registry mapping RF file extensions to lazy read-only format readers."""

    def __init__(self) -> None:
        self._specs: dict[str, FormatReaderSpec] = {}
        self._order: list[str] = []
        self._builtin_ids: set[str] = set()
        self._seen_eps: set[tuple[str, str, str]] = set()
        self._plugin_descriptors: list[PluginDescriptor] = []

    def register(
        self, spec: FormatReaderSpec, *, prepend: bool = False, builtin: bool = False
    ) -> None:
        """Register a FormatReaderSpec (compound extensions like .rfpack.zip match first)."""
        self._specs[spec.format_id] = spec
        if builtin:
            self._builtin_ids.add(spec.format_id)
        if spec.format_id in self._order:
            self._order.remove(spec.format_id)
        if prepend:
            self._order.insert(0, spec.format_id)
        else:
            self._order.append(spec.format_id)

    def discover_entry_points(self, group: str = ENTRY_POINT_GROUP) -> list[str]:
        """Discover external FormatReaderSpec plugins via importlib.metadata.entry_points."""
        added: list[str] = []
        for ep in importlib.metadata.entry_points(group=group):
            ep_key = (group, ep.name, ep.value)
            if ep_key in self._seen_eps:
                continue
            self._seen_eps.add(ep_key)
            try:
                loaded = ep.load()
                specs = _coerce_format_specs(loaded)
                reg_ids: list[str] = []
                skipped_ids: list[str] = []
                for spec in specs:
                    if spec.format_id in self._specs:
                        skipped_ids.append(spec.format_id)
                        continue
                    self.register(spec)
                    reg_ids.append(spec.format_id)
                    added.append(spec.format_id)
                if reg_ids:
                    status = "loaded"
                elif skipped_ids and any(sid in self._builtin_ids for sid in skipped_ids):
                    status = "builtin_shadowed"
                else:
                    status = "duplicate_ignored"
                self._plugin_descriptors.append(
                    PluginDescriptor(
                        group=group,
                        name=ep.name,
                        value=ep.value,
                        status=status,
                        registered_ids=tuple(reg_ids),
                    )
                )
            except Exception as exc:  # pragma: no cover - defensive external plugin boundary
                self._plugin_descriptors.append(
                    PluginDescriptor(
                        group=group,
                        name=ep.name,
                        value=ep.value,
                        status="error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
        return added

    def discovered_plugins(self) -> list[PluginDescriptor]:
        """Return entry-point discovery metadata recorded by this registry."""
        return list(self._plugin_descriptors)

    def get(self, format_id: str) -> FormatReaderSpec | None:
        """Return FormatReaderSpec by ID."""
        return self._specs.get(format_id)

    def get_for_path(self, path: str | Path) -> FormatReaderSpec | None:
        """Resolve the matching FormatReaderSpec for a path (longest matched extension wins)."""
        name = Path(path).name.lower()
        suffix = Path(name).suffix.lower()
        best: FormatReaderSpec | None = None
        best_len = -1
        for fid in self._order:
            spec = self._specs[fid]
            matched_len = -1
            for ext in spec.extensions:
                ext_l = ext.lower()
                if name.endswith(ext_l) and len(ext_l) > matched_len:
                    matched_len = len(ext_l)
            if (
                spec.pattern is not None
                and re.fullmatch(spec.pattern, suffix)
                and len(suffix) > matched_len
            ):
                matched_len = len(suffix)
            if matched_len > best_len:
                best = spec
                best_len = matched_len
        return best

    def read(self, path: str | Path, **kwargs: Any) -> Any:
        """Dispatch a file path to the matching read-only format reader."""
        spec = self.get_for_path(path)
        if spec is None:
            raise ValueError(
                f"No registered format reader matches {Path(path).name!r}. "
                f"Supported formats: {', '.join(self.list_format_ids())}."
            )
        reader = spec.load_reader()
        return reader(path, **kwargs)

    def list_format_ids(self) -> list[str]:
        """Return registered format IDs in dispatch order."""
        return list(self._order)

    def list_formats(self) -> list[dict[str, Any]]:
        """Return JSON-serializable metadata for all registered format readers."""
        return [
            {
                "format_id": self._specs[fid].format_id,
                "extensions": list(self._specs[fid].extensions),
                "pattern": self._specs[fid].pattern,
                "module": self._specs[fid].module_name,
                "loader": self._specs[fid].loader_name,
                "description": self._specs[fid].description,
            }
            for fid in self._order
        ]


def create_default_format_registry(*, load_entry_points: bool = True) -> FormatReaderRegistry:
    """Create a FormatReaderRegistry pre-populated with all built-in RF file-format readers."""
    reg = FormatReaderRegistry()
    for spec in _BUILTIN_FORMAT_SPECS:
        reg.register(spec, builtin=True)
    if load_entry_points:
        reg.discover_entry_points()
    return reg
