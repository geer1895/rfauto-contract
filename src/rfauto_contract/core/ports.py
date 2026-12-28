"""Shared multi-port ordering, input-port detection, and port-name alignment helpers."""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from rfauto_contract.core.models import NetworkData

# Ordered priority for recognizing named common/input ports (case-insensitive).
_INPUT_PORT_PRIORITY: tuple[str, ...] = (
    "P0",
    "IN",
    "INPUT",
    "SUM",
    "COM",
    "PORT_IN",
)
_INPUT_PORT_SET = frozenset(_INPUT_PORT_PRIORITY)


def normalize_port_name(name: str) -> str:
    """Normalize a Touchstone port label for exact case-insensitive matching."""
    return re.sub(r"\s+", " ", name.strip()).upper()


def permute_network(net: NetworkData, order_1based: Sequence[int]) -> NetworkData:
    """Return a copy of ``net`` with ports reordered by a 1-based permutation.

    New port ``k`` (1-based) corresponds to old port ``order_1based[k - 1]``.
    """
    n_ports = net.n_ports
    order = [int(p) for p in order_1based]
    if len(order) != n_ports or set(order) != set(range(1, n_ports + 1)):
        raise ValueError(
            f"port_map must be a permutation of 1..{n_ports}, got {order!r}."
        )
    idx = [p - 1 for p in order]
    is_identity = idx == list(range(n_ports))
    s_new = net.s[:, idx, :][:, :, idx].copy()
    z0_new = net.z0[idx].copy() if net.z0.ndim == 1 else net.z0[:, idx].copy()
    if net.port_names:
        port_names_new = tuple(
            net.port_names[i] if i < len(net.port_names) else "" for i in idx
        )
    else:
        port_names_new = ()
    noise_new = net.noise if (is_identity or n_ports != 2) else None
    return NetworkData(
        freq_hz=net.freq_hz,
        s=s_new,
        z0=z0_new,
        source_path=net.source_path,
        name=net.name,
        noise=noise_new,
        reference_issues=net.reference_issues,
        port_names=port_names_new,
        is_renormalized=net.is_renormalized,
        header_warnings=net.header_warnings,
    )


def detect_input_port(net: NetworkData) -> int:
    """Detect the 0-based input/common port index.

    Priority:
      1. Exact normalized match in ``net.port_names`` against
         ``P0 / IN / INPUT / SUM / COM / PORT_IN``.
      2. For ``N >= 3`` finite networks, energy topology inference looking for the
         common feed port connected strongly to the most other ports (breaking ties
         in favor of Port 1 / index 0 so symmetric networks stay unchanged).
    """
    n_ports = net.n_ports
    if n_ports <= 1:
        return 0

    if net.port_names:
        norm_names = [normalize_port_name(nm) for nm in net.port_names[:n_ports]]
        for token in _INPUT_PORT_PRIORITY:
            for idx, nm in enumerate(norm_names):
                if nm == token:
                    return idx
        # Also allow delimiters such as "PORT_IN_1" or "RF_IN" only if unambiguous exact suffix?
        # Keep strict matching to the canonical token set per spec.

    if n_ports < 3 or not net.is_finite:
        return 0

    # Mean power matrix |S_ij|^2 averaged over frequency, zeroing diagonal.
    power = np.mean(np.abs(net.s) ** 2, axis=0)
    np.fill_diagonal(power, 0.0)
    peak = float(np.max(power))
    if peak < 1e-6:
        return 0

    # A common/input port (e.g., 1-to-N divider/coupler sum port) transmits significant
    # energy to multiple distinct ports (>= 25% of the peak off-diagonal link energy).
    thresh = 0.25 * peak
    fanout = np.sum(power >= thresh, axis=0)
    tx_energy = np.sum(power, axis=0)
    max_fanout = int(np.max(fanout))
    # Only override default Port 1 when topology shows a clear fanout hub (fanout >= 2)
    # strictly superior to Port 1 or carrying strictly higher total transmission energy.
    if max_fanout < 2:
        best_e = float(np.max(tx_energy))
        if best_e > float(tx_energy[0]) * 1.05 + 1e-9:
            return int(np.argmax(tx_energy))
        return 0

    best_idx = 0
    best_fan = int(fanout[0])
    best_energy = float(tx_energy[0])
    for j in range(1, n_ports):
        f_j = int(fanout[j])
        e_j = float(tx_energy[j])
        if f_j > best_fan or (f_j == best_fan and e_j > best_energy * 1.05 + 1e-9):
            best_idx = j
            best_fan = f_j
            best_energy = e_j
    return best_idx


def detect_output_ports(net: NetworkData, p_in: int | None = None) -> list[int]:
    """Return 0-based non-input port indices ordered by descending energy from ``p_in``."""
    in_idx = detect_input_port(net) if p_in is None else int(p_in)
    if net.n_ports <= 1:
        return [0]
    if not net.is_finite:
        return [k for k in range(net.n_ports) if k != in_idx]
    energies = [
        (float(np.mean(np.abs(net.s[:, k, in_idx]) ** 2)), k)
        for k in range(net.n_ports)
        if k != in_idx
    ]
    # Keep deterministic ascending index order on ties (standard symmetric networks).
    max_e = max((e for e, _ in energies), default=0.0)
    if max_e < 1e-12:
        return [k for k in range(net.n_ports) if k != in_idx]
    energies.sort(key=lambda item: (-round(item[0], 9), item[1]))
    return [k for _, k in energies]


def select_dominant_transmission_pair(
    net: NetworkData, p_in: int | None = None
) -> tuple[int, int]:
    """Return 0-based ``(row_out, col_in)`` for the strongest transmission arm from ``p_in``."""
    if net.n_ports <= 1:
        return 0, 0
    in_idx = detect_input_port(net) if p_in is None else int(p_in)
    outs = detect_output_ports(net, in_idx)
    if not outs:
        return in_idx, in_idx
    return outs[0], in_idx


def infer_port_alignment(base: NetworkData, cand: NetworkData) -> list[int] | None:
    """Infer a 1-based permutation aligning ``cand``'s ports to ``base``'s ``port_names``.

    Returns ``None`` when port counts differ or either network lacks a complete, unique,
    matching set of normalized port names.
    """
    n_ports = base.n_ports
    if cand.n_ports != n_ports:
        return None
    if len(base.port_names) < n_ports or len(cand.port_names) < n_ports:
        return None
    b_norm = [normalize_port_name(nm) for nm in base.port_names[:n_ports]]
    c_norm = [normalize_port_name(nm) for nm in cand.port_names[:n_ports]]
    if any(not nm for nm in b_norm) or any(not nm for nm in c_norm):
        return None
    if len(set(b_norm)) != n_ports or len(set(c_norm)) != n_ports:
        return None
    if set(b_norm) != set(c_norm):
        return None
    cand_pos = {nm: idx + 1 for idx, nm in enumerate(c_norm)}
    return [cand_pos[nm] for nm in b_norm]


def port_name_for_index(net: NetworkData, port_1based: int) -> str | None:
    """Return non-empty port label for a 1-based port index, or ``None`` if unavailable."""
    idx = port_1based - 1
    if 0 <= idx < len(net.port_names):
        label = net.port_names[idx].strip()
        return label if label else None
    return None
