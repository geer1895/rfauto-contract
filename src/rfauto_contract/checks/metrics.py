"""Plugin-based MetricRegistry for declarative RF frequency-band assertions (29 metrics)."""

from __future__ import annotations

import importlib.metadata
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from rfauto_contract.bounds.active_two_port import compute_two_port_invariants
from rfauto_contract.core.models import NetworkData, SpecRuleConfig
from rfauto_contract.core.ports import detect_input_port, detect_output_ports
from rfauto_contract.core.protocols import PluginDescriptor
from rfauto_contract.core.units import (
    parse_angle_deg,
    parse_db,
    parse_dimensionless,
    parse_time_s,
)

MetricFn = Callable[
    [NetworkData, SpecRuleConfig, npt.NDArray[np.bool_], list[tuple[int, int]] | None],
    tuple[npt.NDArray[np.float64], float, str],
]


@dataclass(frozen=True, slots=True)
class MetricDefinition:
    """Metadata + evaluator registered in MetricRegistry."""

    name: str
    category: str
    units: str
    description: str
    fn: MetricFn


ENTRY_POINT_GROUP = "rfauto_contract.metrics"


class MetricRegistry:
    """Extensible plugin registry mapping metric names to vectorized evaluators."""

    def __init__(self) -> None:
        self._metrics: dict[str, MetricDefinition] = {}
        self._builtin_ids: set[str] = set()
        self._seen_eps: set[tuple[str, str, str]] = set()
        self._plugin_descriptors: list[PluginDescriptor] = []

    def register(
        self,
        name: str,
        fn: MetricFn,
        *,
        category: str = "scalar",
        units: str = "",
        description: str = "",
        builtin: bool = False,
    ) -> None:
        key = name.strip().lower()
        self._metrics[key] = MetricDefinition(
            name=key, category=category, units=units, description=description, fn=fn
        )
        if builtin:
            self._builtin_ids.add(key)

    def register_definition(self, defn: MetricDefinition) -> None:
        """Register a pre-constructed MetricDefinition plugin."""
        key = defn.name.strip().lower()
        self._metrics[key] = MetricDefinition(
            name=key,
            category=defn.category,
            units=defn.units,
            description=defn.description,
            fn=defn.fn,
        )

    def discover_entry_points(self, group: str = ENTRY_POINT_GROUP) -> list[str]:
        """Discover external MetricDefinition plugins via importlib.metadata.entry_points."""
        added: list[str] = []
        for ep in importlib.metadata.entry_points(group=group):
            ep_key = (group, ep.name, ep.value)
            if ep_key in self._seen_eps:
                continue
            self._seen_eps.add(ep_key)
            try:
                loaded: Any = ep.load()
                if isinstance(loaded, MetricDefinition):
                    items: list[MetricDefinition] = [loaded]
                elif callable(loaded):
                    res = loaded()
                    if isinstance(res, MetricDefinition):
                        items = [res]
                    elif isinstance(res, Iterable) and not isinstance(res, (str, bytes, dict)):
                        items = []
                        for m in res:
                            if not isinstance(m, MetricDefinition):
                                raise TypeError(f"Unsupported metric plugin entry item: {m!r}")
                            items.append(m)
                        if not items:
                            raise TypeError(f"Empty metric plugin entry iterable: {res!r}")
                    else:
                        raise TypeError(f"Unsupported metric plugin return: {res!r}")
                elif isinstance(loaded, Iterable) and not isinstance(loaded, (str, bytes, dict)):
                    items = []
                    for m in loaded:
                        if not isinstance(m, MetricDefinition):
                            raise TypeError(f"Unsupported metric plugin entry item: {m!r}")
                        items.append(m)
                    if not items:
                        raise TypeError(f"Empty metric plugin entry iterable: {loaded!r}")
                else:
                    raise TypeError(f"Unsupported metric plugin entry: {loaded!r}")

                reg_ids: list[str] = []
                skipped_ids: list[str] = []
                for defn in items:
                    key = defn.name.strip().lower()
                    if key in self._metrics:
                        skipped_ids.append(key)
                        continue
                    self.register_definition(defn)
                    reg_ids.append(key)
                    added.append(key)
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

    def get(self, name: str) -> MetricDefinition | None:
        return self._metrics.get(name.strip().lower())

    def list_metrics(self) -> list[MetricDefinition]:
        return [self._metrics[k] for k in sorted(self._metrics)]

    def evaluate(
        self,
        net: NetworkData,
        rule: SpecRuleConfig,
        mask: npt.NDArray[np.bool_],
        *,
        differential_pairs: list[tuple[int, int]] | None = None,
    ) -> tuple[npt.NDArray[np.float64], float, str]:
        defn = self.get(rule.metric)
        if defn is None:
            raise ValueError(f"Unsupported spec metric: {rule.metric!r}")
        return defn.fn(net, rule, mask, differential_pairs)


def _ij(net: NetworkData, rule: SpecRuleConfig, metric: str) -> tuple[int, int]:
    if rule.port_out is None or rule.port_in is None:
        raise ValueError(f"Metric {metric!r} requires both port_out and port_in.")
    if rule.port_out > net.n_ports or rule.port_in > net.n_ports:
        raise ValueError(
            f"Port ({rule.port_out},{rule.port_in}) exceeds network n_ports={net.n_ports}."
        )
    return rule.port_out - 1, rule.port_in - 1


def _m_s_db(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "s_db")
    mag = np.maximum(np.abs(net.s[mask, i, j]), 1e-15)
    return np.asarray(20.0 * np.log10(mag), dtype=np.float64), parse_db(rule.limit), "dB"


def _m_return_loss_db(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "return_loss_db")
    mag = np.maximum(np.abs(net.s[mask, i, j]), 1e-15)
    return np.asarray(-20.0 * np.log10(mag), dtype=np.float64), parse_db(rule.limit), "dB"


def _m_s_mag(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "s_mag")
    return (
        np.asarray(np.abs(net.s[mask, i, j]), dtype=np.float64),
        parse_dimensionless(rule.limit),
        "linear",
    )


def _m_s_phase_deg(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "s_phase_deg")
    return (
        np.asarray(np.degrees(np.angle(net.s[mask, i, j])), dtype=np.float64),
        parse_angle_deg(rule.limit),
        "deg",
    )


def _m_phase_unwrap_deg(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "phase_unwrap_deg")
    return (
        np.asarray(np.degrees(np.unwrap(np.angle(net.s[mask, i, j]))), dtype=np.float64),
        parse_angle_deg(rule.limit),
        "deg",
    )


def _m_vswr(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "vswr")
    gamma = np.abs(net.s[mask, i, j])
    vswr = np.where(gamma < 1.0 - 1e-12, (1.0 + gamma) / np.maximum(1.0 - gamma, 1e-12), np.inf)
    return np.asarray(vswr, dtype=np.float64), parse_dimensionless(rule.limit), "VSWR"


def _make_group_delay_fn(scale: float, units: str) -> MetricFn:
    def _fn(
        net: NetworkData,
        rule: SpecRuleConfig,
        mask: npt.NDArray[np.bool_],
        _pairs: list[tuple[int, int]] | None,
    ) -> tuple[npt.NDArray[np.float64], float, str]:
        i, j = _ij(net, rule, f"group_delay_{units}")
        sub_f = net.freq_hz[mask]
        if sub_f.size < 2:
            raise ValueError(f"Metric group_delay_{units!r} requires >= 2 points in band.")
        phase_rad = np.unwrap(np.angle(net.s[mask, i, j]))
        tau_s = -np.gradient(phase_rad, 2.0 * np.pi * sub_f)
        return (
            np.asarray(tau_s * scale, dtype=np.float64),
            parse_time_s(rule.limit) * scale,
            units,
        )

    return _fn


def _aaa_rational_group_delay_s(
    freqs_hz: npt.NDArray[np.float64],
    sij: npt.NDArray[np.complex128],
) -> tuple[npt.NDArray[np.float64], str]:
    """Compute wrapping-free group delay via analytic derivative of AAA barycentric rational fit.

    Peels the gross linear phase delay using the wrapped conjugate product so 2*pi wraps
    never corrupt the fit, differentiates R(x) = N(x)/D(x) analytically (using the exact
    Schneider-Werner formula at support points), and gracefully falls back to unwrapped
    np.gradient if the sweep is too short or the rational fit is ill-conditioned.
    """
    n = freqs_hz.size
    if n < 7:
        phase_rad = np.unwrap(np.angle(sij))
        return (
            np.asarray(-np.gradient(phase_rad, 2.0 * np.pi * freqs_hz), dtype=np.float64),
            "gradient_fallback",
        )

    from rfauto_contract.checks.aaa import aaa_eval, aaa_fit

    d_w = 2.0 * np.pi * np.diff(freqs_hz)
    valid_d = (np.abs(sij[1:]) > 1e-9) & (np.abs(sij[:-1]) > 1e-9) & (d_w > 0.0)
    if int(np.sum(valid_d)) < 3:
        phase_rad = np.unwrap(np.angle(sij))
        return (
            np.asarray(-np.gradient(phase_rad, 2.0 * np.pi * freqs_hz), dtype=np.float64),
            "gradient_fallback",
        )

    d_phi_wrap = np.angle(sij[1:] * np.conj(sij[:-1]))
    tau_hat = -float(np.median(d_phi_wrap[valid_d] / d_w[valid_d]))
    env = sij * np.exp(1j * 2.0 * np.pi * freqs_hz * tau_hat)

    f_lo = float(freqs_hz[0])
    f_span = max(float(freqs_hz[-1] - f_lo), 1.0)
    x = (freqs_hz - f_lo) / f_span

    # Constant envelope -> exact delay tau_hat with zero derivative!
    env_mean = complex(np.mean(env))
    scale_env = max(float(np.max(np.abs(env))), 1e-12)
    if float(np.max(np.abs(env - env_mean))) <= 1e-4 * scale_env:
        return np.full(n, tau_hat, dtype=np.float64), "aaa_rational"

    try:
        zj, fj, wj = aaa_fit(x, env, tol=1e-3, max_order=min(20, n // 2))
        if zj.size < 2:
            raise ValueError("AAA yielded < 2 support points")
        r_vals = aaa_eval(x, zj, fj, wj)
        rel_err = float(np.max(np.abs(env - r_vals))) / scale_env
        if not math.isfinite(rel_err) or rel_err > 0.05:
            raise ValueError(f"AAA fit residual {rel_err:.4f} too large")

        # Analytic barycentric derivative R'(x) without finite differences or np.unwrap.
        m_sup = zj.size
        r_prime = np.empty(n, dtype=np.complex128)
        diff = x[:, np.newaxis] - zj[np.newaxis, :]
        exact_mask = np.abs(diff) < 1e-14
        has_exact = np.any(exact_mask, axis=1)
        non_exact = ~has_exact
        if np.any(non_exact):
            d_ne = diff[non_exact]
            c1 = 1.0 / d_ne
            c2 = -c1 * c1
            num = c1 @ (wj * fj)
            den = c1 @ wj
            num_p = c2 @ (wj * fj)
            den_p = c2 @ wj
            den_safe = np.where(np.abs(den) > 1e-30, den, 1e-30)
            r_prime[non_exact] = (num_p * den - num * den_p) / (den_safe * den_safe)
        if np.any(has_exact):
            for idx in np.where(has_exact)[0]:
                k = int(np.argmax(exact_mask[idx]))
                wk = wj[k]
                if abs(wk) < 1e-30:
                    raise ValueError("Degenerate barycentric weight at support point")
                other = np.arange(m_sup) != k
                r_prime[idx] = -np.sum(
                    (wj[other] / wk) * (fj[k] - fj[other]) / (zj[k] - zj[other])
                )

        r_safe = np.where(np.abs(r_vals) > 1e-12, r_vals, np.nan)
        tau_env = -np.imag(r_prime / r_safe) / (2.0 * math.pi * f_span)
        tau_tot = tau_hat + tau_env
        if not bool(np.all(np.isfinite(tau_tot))):
            raise ValueError("Non-finite AAA group delay")
        return np.asarray(tau_tot, dtype=np.float64), "aaa_rational"
    except Exception:
        phase_rad = np.unwrap(np.angle(sij))
        return (
            np.asarray(-np.gradient(phase_rad, 2.0 * np.pi * freqs_hz), dtype=np.float64),
            "gradient_fallback",
        )


def _m_group_delay_aaa_ns(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "group_delay_aaa_ns")
    sub_f = net.freq_hz[mask]
    if sub_f.size < 2:
        raise ValueError("Metric 'group_delay_aaa_ns' requires >= 2 points in band.")
    tau_s, _method = _aaa_rational_group_delay_s(sub_f, net.s[mask, i, j])
    return np.asarray(tau_s * 1e9, dtype=np.float64), parse_time_s(rule.limit) * 1e9, "ns"


def _m_phase_linearity_deg(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    """Deviation from best-fit linear phase (degrees) using wrapping-free AAA delay."""
    i, j = _ij(net, rule, "phase_linearity_deg")
    sub_f = net.freq_hz[mask]
    if sub_f.size < 3:
        raise ValueError("Metric 'phase_linearity_deg' requires >= 3 points in band.")
    sij = net.s[mask, i, j]
    # Peel linear delay via AAA median/rational group delay before checking residual angle,
    # avoiding 2*pi unwrapping jumps on noisy or wide-delay links.
    tau_s, _method = _aaa_rational_group_delay_s(sub_f, sij)
    tau_lin = float(np.median(tau_s)) if np.all(np.isfinite(tau_s)) else 0.0
    env = sij * np.exp(1j * 2.0 * math.pi * sub_f * tau_lin)
    ang_res = np.unwrap(np.angle(env))
    # Remove constant phase offset and any tiny residual linear slope.
    coeffs = np.polyfit(sub_f - float(sub_f[0]), ang_res, deg=1)
    dev_deg = np.abs(np.degrees(ang_res - np.polyval(coeffs, sub_f - float(sub_f[0]))))
    return np.asarray(dev_deg, dtype=np.float64), parse_angle_deg(rule.limit), "deg"


def _m_group_delay_ripple_ps(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "group_delay_ripple_ps")
    sub_f = net.freq_hz[mask]
    if sub_f.size < 3:
        raise ValueError("Metric 'group_delay_ripple_ps' requires >= 3 points in band.")
    phase_rad = np.unwrap(np.angle(net.s[mask, i, j]))
    tau_ps = -np.gradient(phase_rad, 2.0 * np.pi * sub_f) * 1e12
    ripple_ps = float(np.max(tau_ps) - np.min(tau_ps))
    return (
        np.full(sub_f.shape, ripple_ps, dtype=np.float64),
        parse_time_s(rule.limit) * 1e12,
        "ps",
    )


def _m_passband_ripple_db(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "passband_ripple_db")
    sub_f = net.freq_hz[mask]
    s_db = 20.0 * np.log10(np.maximum(np.abs(net.s[mask, i, j]), 1e-15))
    ripple = float(np.max(s_db) - np.min(s_db))
    return np.full(sub_f.shape, ripple, dtype=np.float64), parse_db(rule.limit), "dB"


def _m_ild_db(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    i, j = _ij(net, rule, "ild_db")
    sub_f = net.freq_hz[mask]
    if sub_f.size < 4:
        raise ValueError("Metric 'ild_db' requires >= 4 frequency points in band.")
    s_db = 20.0 * np.log10(np.maximum(np.abs(net.s[mask, i, j]), 1e-15))
    f_norm = (sub_f - float(sub_f[0])) / max(float(sub_f[-1] - sub_f[0]), 1.0)
    poly = np.polyfit(f_norm, s_db, deg=min(2, sub_f.size - 2))
    resid = np.abs(s_db - np.polyval(poly, f_norm))
    return np.asarray(resid, dtype=np.float64), parse_db(rule.limit), "dB"


def _m_icr_db(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    """Insertion-loss-to-crosstalk ratio (20*log10(|S21|) - 20*log10(max_xtalk))."""
    if net.n_ports < 3:
        raise ValueError("Metric 'icr_db' requires at least 3 ports.")
    i, j = _ij(net, rule, "icr_db")
    sub_s = net.s[mask]
    thru_db = 20.0 * np.log10(np.maximum(np.abs(sub_s[:, i, j]), 1e-15))
    xtalk = np.zeros(sub_s.shape[0], dtype=np.float64)
    for k in range(net.n_ports):
        if k not in (i, j):
            xtalk = np.maximum(xtalk, np.abs(sub_s[:, k, j]))
    xtalk_db = 20.0 * np.log10(np.maximum(xtalk, 1e-15))
    return np.asarray(thru_db - xtalk_db, dtype=np.float64), parse_db(rule.limit), "dB"


def _wrap_to_180_deg(angle_deg: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return np.asarray(((angle_deg + 180.0) % 360.0) - 180.0, dtype=np.float64)


def _m_phase_balance_deg(
    net: NetworkData,
    rule: SpecRuleConfig,
    mask: npt.NDArray[np.bool_],
    _pairs: list[tuple[int, int]] | None,
) -> tuple[npt.NDArray[np.float64], float, str]:
    if net.n_ports < 3:
        raise ValueError("phase_balance_deg requires at least a 3-port network.")
    sub_s = net.s[mask]
    p_in = (rule.port_in - 1) if rule.port_in is not None else detect_input_port(net)
    if p_in < 0 or p_in >= net.n_ports:
        raise ValueError(f"port_in={rule.port_in} out of range [1, {net.n_ports}]")
    default_outs = detect_output_ports(net, p_in)
    if rule.port_out is not None and rule.port_out_2 is not None:
        out1, out2 = rule.port_out - 1, rule.port_out_2 - 1
    elif rule.port_out is not None:
        out1 = rule.port_out - 1
        out2 = next(k for k in default_outs if k != out1)
    else:
        out1, out2 = default_outs[0], default_outs[1]
    for p_idx in (out1, out2):
        if p_idx < 0 or p_idx >= net.n_ports:
            raise ValueError(f"Output port index {p_idx + 1} out of range [1, {net.n_ports}]")
    nominal_deg = (
        float(rule.nominal_phase_diff_deg) if rule.nominal_phase_diff_deg is not None else 0.0
    )
    denom = np.where(np.abs(sub_s[:, out2, p_in]) > 1e-15, sub_s[:, out2, p_in], np.nan)
    diff_deg = np.degrees(np.angle(sub_s[:, out1, p_in] / denom))
    # Signed wrapped deviation from nominal (0 deg Wilkinson, 90 deg hybrid, 180 deg balun).
    err_deg = np.abs(_wrap_to_180_deg(diff_deg - nominal_deg))
    return (
        np.asarray(err_deg, dtype=np.float64),
        parse_angle_deg(rule.limit),
        "deg",
    )


def _make_mixed_mode_fn(metric: str) -> MetricFn:
    def _fn(
        net: NetworkData,
        rule: SpecRuleConfig,
        mask: npt.NDArray[np.bool_],
        pairs: list[tuple[int, int]] | None,
    ) -> tuple[npt.NDArray[np.float64], float, str]:
        from rfauto_contract.checks.mask_assertions import compute_mixed_mode_s

        if pairs is None:
            raise ValueError(
                f"Mixed-mode metric {metric!r} requires device.differential_pairs declaration."
            )
        n_pairs = len(pairs)
        if n_pairs < 1 or net.n_ports < 2 * n_pairs:
            raise ValueError(
                f"Mixed-mode metric {metric!r} requires >= {2 * max(n_pairs, 1)} ports "
                f"for {n_pairs} differential pair(s), got {net.n_ports}."
            )
        s_mm = compute_mixed_mode_s(net.s[mask], pairs)
        k = n_pairs
        block_offset = {"sdd": (0, 0), "sdc": (0, k), "scd": (k, 0), "scc": (k, k)}[metric[:3]]
        po = (rule.port_out - 1) if rule.port_out is not None else min(1, k - 1)
        pi = (rule.port_in - 1) if rule.port_in is not None else 0
        if not (0 <= po < k) or not (0 <= pi < k):
            raise ValueError(
                f"Mixed-mode port indices must lie in [1, {k}] (number of differential "
                f"pairs), got ({po + 1},{pi + 1})."
            )
        entry = s_mm[:, block_offset[0] + po, block_offset[1] + pi]
        if metric.endswith("_mag"):
            return (
                np.asarray(np.abs(entry), dtype=np.float64),
                parse_dimensionless(rule.limit),
                "linear",
            )
        mag = np.maximum(np.abs(entry), 1e-15)
        return np.asarray(20.0 * np.log10(mag), dtype=np.float64), parse_db(rule.limit), "dB"

    return _fn


def _make_active_fn(metric: str, inv_key: str, *, is_db: bool = False) -> MetricFn:
    def _fn(
        net: NetworkData,
        rule: SpecRuleConfig,
        mask: npt.NDArray[np.bool_],
        _pairs: list[tuple[int, int]] | None,
    ) -> tuple[npt.NDArray[np.float64], float, str]:
        if net.n_ports != 2:
            raise ValueError(f"Metric {metric!r} requires a 2-port network.")
        if inv_key in ("mu_prime", "b1"):
            from rfauto_contract.bounds.stability_circles import (
                compute_b1_factor,
                compute_stability_circles,
            )

            if inv_key == "b1":
                vals = np.asarray(compute_b1_factor(net.s[mask]), dtype=np.float64)
                return vals, parse_dimensionless(rule.limit), "b1"
            vals = np.asarray(compute_stability_circles(net.s[mask])["mu_prime"], dtype=np.float64)
            return vals, parse_dimensionless(rule.limit), "mu_prime"
        inv = compute_two_port_invariants(net.s[mask])
        vals = np.asarray(inv[inv_key], dtype=np.float64)
        if is_db:
            return vals, parse_db(rule.limit), "dB"
        return vals, parse_dimensionless(rule.limit), inv_key

    return _fn


def _make_noise_fn(metric: str) -> MetricFn:
    def _fn(
        net: NetworkData,
        rule: SpecRuleConfig,
        mask: npt.NDArray[np.bool_],
        _pairs: list[tuple[int, int]] | None,
    ) -> tuple[npt.NDArray[np.float64], float, str]:
        if net.noise is None:
            raise ValueError(f"Metric {metric!r} requires noise parameters in Touchstone file.")
        nf = net.noise
        issues = nf.integrity_issues()
        if issues:
            raise ValueError(
                f"Metric {metric!r} refused: noise block fails integrity ({'; '.join(issues)})."
            )
        sub_f = net.freq_hz[mask]
        f_lo_req = float(sub_f[0])
        f_hi_req = float(sub_f[-1])
        nf_lo = float(nf.freq_hz[0])
        nf_hi = float(nf.freq_hz[-1])
        tol_lo = max(1.0, 1e-6 * abs(f_lo_req))
        tol_hi = max(1.0, 1e-6 * abs(f_hi_req))
        if f_lo_req < nf_lo - tol_lo or f_hi_req > nf_hi + tol_hi:
            # Never flat-clamp (np.interp edge hold) noise parameters outside their coverage.
            raise ValueError(
                f"Metric {metric!r} refused: band samples [{f_lo_req / 1e9:.6g}, "
                f"{f_hi_req / 1e9:.6g}] GHz extend beyond noise-parameter coverage "
                f"[{nf_lo / 1e9:.6g}, {nf_hi / 1e9:.6g}] GHz (extrapolation forbidden)."
            )
        if metric == "nfmin_db":
            return (
                np.asarray(np.interp(sub_f, nf.freq_hz, nf.nfmin_db), dtype=np.float64),
                parse_db(rule.limit),
                "dB",
            )
        from rfauto_contract.bounds.noise_circles import (
            compute_noise_factor_at_gamma,
            source_gamma_in_noise_frame,
        )

        # A 50-Ohm source expressed in the noise-parameter reference frame nf.z0_ohm
        # (Moebius map; equals 0 only when nf.z0_ohm == 50 Ohm).
        gamma_50 = source_gamma_in_noise_frame(50.0, nf.z0_ohm)
        nf50_vals = np.array(
            [
                10.0
                * math.log10(
                    max(
                        compute_noise_factor_at_gamma(
                            float(nf.nfmin_db[idx]),
                            complex(nf.gamma_opt[idx]),
                            float(nf.rn_ohm[idx]),
                            gamma_50,
                            z0_ohm=nf.z0_ohm,
                        ),
                        1e-12,
                    )
                )
                for idx in range(nf.freq_hz.shape[0])
            ],
            dtype=np.float64,
        )
        return (
            np.asarray(np.interp(sub_f, nf.freq_hz, nf50_vals), dtype=np.float64),
            parse_db(rule.limit),
            "dB",
        )

    return _fn


def create_default_metric_registry(*, load_entry_points: bool = True) -> MetricRegistry:
    """Create a MetricRegistry pre-populated with all 29 built-in RF/SI/noise metrics."""
    reg = MetricRegistry()
    reg.register("s_db", _m_s_db, category="scalar", units="dB", description="S_ij magnitude (dB)")
    reg.register(
        "return_loss_db",
        _m_return_loss_db,
        category="scalar",
        units="dB",
        description="Positive return loss -20log10|S_ii| (dB)",
    )
    reg.register("s_mag", _m_s_mag, category="scalar", units="linear", description="|S_ij| linear")
    reg.register(
        "s_phase_deg", _m_s_phase_deg, category="scalar", units="deg", description="Wrapped phase"
    )
    reg.register(
        "phase_unwrap_deg",
        _m_phase_unwrap_deg,
        category="scalar",
        units="deg",
        description="Unwrapped phase (deg)",
    )
    reg.register("vswr", _m_vswr, category="scalar", units="VSWR", description="Port VSWR")
    reg.register(
        "group_delay_s",
        _make_group_delay_fn(1.0, "s"),
        category="time",
        units="s",
        description="Group delay (s)",
    )
    reg.register(
        "group_delay_ns",
        _make_group_delay_fn(1e9, "ns"),
        category="time",
        units="ns",
        description="Group delay (ns)",
    )
    reg.register(
        "group_delay_aaa_ns",
        _m_group_delay_aaa_ns,
        category="time",
        units="ns",
        description="Wrapping-free AAA rational group delay (ns, gradient fallback)",
    )
    reg.register(
        "phase_linearity_deg",
        _m_phase_linearity_deg,
        category="time",
        units="deg",
        description="Deviation from best-fit linear phase (deg, wrapping-free AAA peeled)",
    )
    reg.register(
        "group_delay_ripple_ps",
        _m_group_delay_ripple_ps,
        category="time",
        units="ps",
        description="Peak-to-peak group delay ripple (ps)",
    )
    reg.register(
        "passband_ripple_db",
        _m_passband_ripple_db,
        category="scalar",
        units="dB",
        description="Peak-to-peak magnitude ripple (dB)",
    )
    reg.register(
        "ild_db",
        _m_ild_db,
        category="si",
        units="dB",
        description="Insertion Loss Deviation vs degree-2 fit (dB)",
    )
    reg.register(
        "icr_db",
        _m_icr_db,
        category="si",
        units="dB",
        description="Insertion-loss-to-crosstalk ratio (dB)",
    )
    reg.register(
        "phase_balance_deg",
        _m_phase_balance_deg,
        category="multiport",
        units="deg",
        description="Phase balance between split arms (deg)",
    )
    for mm in ("sdd_db", "sdd_mag", "scd_db", "sdc_db", "scc_db"):
        u = "linear" if mm.endswith("_mag") else "dB"
        reg.register(
            mm,
            _make_mixed_mode_fn(mm),
            category="mixed_mode",
            units=u,
            description=f"Mixed-mode {mm.upper()} (N-pair: 4/8/12-port)",
        )
    reg.register(
        "stability_k", _make_active_fn("stability_k", "k"), category="active", units="k"
    )
    reg.register(
        "stability_b1", _make_active_fn("stability_b1", "b1"), category="active", units="b1"
    )
    reg.register(
        "stability_mu", _make_active_fn("stability_mu", "mu"), category="active", units="mu"
    )
    reg.register(
        "stability_mu_prime",
        _make_active_fn("stability_mu_prime", "mu_prime"),
        category="active",
        units="mu_prime",
    )
    for active_m in ("mason_u_db", "mag_db", "msg_db"):
        reg.register(
            active_m,
            _make_active_fn(active_m, active_m, is_db=True),
            category="active",
            units="dB",
            description=f"2-port {active_m}",
        )
    reg.register(
        "nfmin_db", _make_noise_fn("nfmin_db"), category="noise", units="dB", description="Fmin"
    )
    reg.register(
        "nf_50ohm_db",
        _make_noise_fn("nf_50ohm_db"),
        category="noise",
        units="dB",
        description="50-Ohm NF",
    )
    reg._builtin_ids.update(reg._metrics.keys())
    if load_entry_points:
        reg.discover_entry_points()
    return reg
