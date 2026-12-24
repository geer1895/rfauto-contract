"""Shared helpers for web API route modules."""

from __future__ import annotations

import json
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from rfauto_contract.core.models import NetworkData, NoiseData
from rfauto_contract.engine.cache import ResultCache
from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone
from rfauto_contract.services.datasets import DatasetCatalogService

DIAG_CACHE = ResultCache(Path(".rfauto_contract_cache"))

_BUILTIN_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("__builtin_bpf_3p5ghz.s2p", "em_simulation", "qs_ring_t", "qs_ring_d"),
    ("__builtin_lna_active.s2p", "vna_measurement", "qs_bfu_t", "qs_bfu_d"),
    ("__builtin_diff_4port.s4p", "em_simulation", "qs_vna_t", "qs_vna_d"),
)


@lru_cache(maxsize=1)
def _builtin_demo_networks() -> dict[str, NetworkData]:
    """Deterministic in-memory demos used only when no on-disk datasets directory exists."""
    # 1. 2-port passive bandpass filter centered at 3.5 GHz
    f1 = np.linspace(1.5e9, 5.5e9, 121)
    u = (f1 - 3.5e9) / 0.28e9
    s21_1 = 0.89 / (1.0 + 1j * (u**3 - 0.75 * u))
    s11_1 = np.sqrt(np.maximum(1.0 - np.abs(s21_1) ** 2 - 0.04, 1e-4)) * np.exp(
        -1j * (0.4 + 2.2 * np.arctan(u))
    )
    m1 = np.zeros((f1.size, 2, 2), dtype=np.complex128)
    m1[:, 0, 0] = s11_1
    m1[:, 1, 1] = s11_1
    m1[:, 1, 0] = s21_1
    m1[:, 0, 1] = s21_1
    net_bpf = NetworkData(
        freq_hz=f1,
        s=m1,
        z0=np.full(2, 50.0 + 0j),
        name="__builtin_bpf_3p5ghz.s2p",
    )

    # 2. 2-port active LNA with noise parameters
    f2 = np.linspace(0.5e9, 6.0e9, 111)
    fn = (f2 - 0.5e9) / 5.5e9
    s11_2 = 0.38 * np.exp(-1j * (0.5 + 3.0 * fn))
    s22_2 = 0.28 * np.exp(-1j * (0.8 + 2.6 * fn))
    s21_2 = (6.8 - 2.4 * fn) * np.exp(-1j * (2.1 + 4.2 * fn))
    s12_2 = (0.04 + 0.03 * fn) * np.exp(1j * (0.9 - 1.5 * fn))
    m2 = np.zeros((f2.size, 2, 2), dtype=np.complex128)
    m2[:, 0, 0] = s11_2
    m2[:, 1, 1] = s22_2
    m2[:, 1, 0] = s21_2
    m2[:, 0, 1] = s12_2
    noise_2 = NoiseData(
        freq_hz=f2,
        nfmin_db=0.65 + 0.85 * fn,
        gamma_opt=np.asarray(0.22 * np.exp(1j * (1.2 - 1.8 * fn)), dtype=np.complex128),
        rn_ohm=18.0 + 10.0 * fn,
        z0_ohm=50.0,
    )
    net_lna = NetworkData(
        freq_hz=f2,
        s=m2,
        z0=np.full(2, 50.0 + 0j),
        name="__builtin_lna_active.s2p",
        noise=noise_2,
    )

    # 3. 4-port symmetric differential interconnect pair
    f3 = np.linspace(0.5e9, 10.0e9, 96)
    tau = 0.16e-9
    atten = np.exp(-0.08 * np.sqrt(f3 / 1e9))
    thru = atten * np.exp(-1j * 2.0 * np.pi * f3 * tau)
    refl = (0.06 + 0.08 * (f3 / 10e9)) * np.exp(-1j * 2.0 * np.pi * f3 * 0.05e-9)
    xt = 0.025 * (f3 / 10e9) * np.exp(-1j * 2.0 * np.pi * f3 * tau)
    m3 = np.zeros((f3.size, 4, 4), dtype=np.complex128)
    for i in range(4):
        m3[:, i, i] = refl
    m3[:, 1, 0] = m3[:, 0, 1] = thru
    m3[:, 3, 2] = m3[:, 2, 3] = thru
    m3[:, 2, 0] = m3[:, 0, 2] = xt
    m3[:, 3, 1] = m3[:, 1, 3] = xt
    m3[:, 3, 0] = m3[:, 0, 3] = 0.6 * xt
    m3[:, 2, 1] = m3[:, 1, 2] = 0.6 * xt
    net_diff = NetworkData(
        freq_hz=f3,
        s=m3,
        z0=np.full(4, 50.0 + 0j),
        name="__builtin_diff_4port.s4p",
    )

    return {
        "__builtin_bpf_3p5ghz.s2p": net_bpf,
        "__builtin_lna_active.s2p": net_lna,
        "__builtin_diff_4port.s4p": net_diff,
    }


def json_resp(status: int, payload: dict[str, Any]) -> tuple[int, str, bytes]:
    return (
        status,
        "application/json; charset=utf-8",
        json.dumps(payload, allow_nan=False).encode("utf-8"),
    )


def load_net_from_payload(payload: dict[str, Any], ds_svc: DatasetCatalogService) -> Any:
    if payload.get("dataset"):
        ds_name = str(payload["dataset"])
        demos = _builtin_demo_networks()
        if ds_name in demos:
            return demos[ds_name]
        p = ds_svc.resolve_dataset_file(ds_name)
        return load_touchstone(p)
    if payload.get("content") is not None:
        raw_name = str(payload.get("filename") or "upload.s2p").strip()
        fname = Path(raw_name).name
        if not fname or fname in (".", ".."):
            raise ValueError(f"Invalid upload filename: {raw_name!r}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp) / fname
            tmp_path.write_text(str(payload["content"]), encoding="utf-8")
            return load_touchstone(tmp_path)
    return None


def _network_to_showcase_item(
    net: NetworkData, filename: str, origin: str, title_key: str, desc_key: str
) -> dict[str, Any]:
    n = net.n_freqs
    idx = np.linspace(0, n - 1, min(n, 140), dtype=int)
    freq_ghz = [round(float(net.freq_hz[i] / 1e9), 4) for i in idx]
    s11_full = 20.0 * np.log10(np.maximum(np.abs(net.s[:, 0, 0]), 1e-12))
    s11 = [round(float(s11_full[i]), 2) for i in idx]
    s21: list[float] | None = None
    s22: list[float] | None = None
    s12: list[float] | None = None
    metrics: dict[str, Any] = {
        "min_s11_db": round(float(np.min(s11_full)), 2),
        "min_s11_ghz": round(float(net.freq_hz[int(np.argmin(s11_full))] / 1e9), 3),
    }
    if net.n_ports >= 2:
        s21_full = 20.0 * np.log10(np.maximum(np.abs(net.s[:, 1, 0]), 1e-12))
        s22_full = 20.0 * np.log10(np.maximum(np.abs(net.s[:, 1, 1]), 1e-12))
        s12_full = 20.0 * np.log10(np.maximum(np.abs(net.s[:, 0, 1]), 1e-12))
        s21 = [round(float(s21_full[i]), 2) for i in idx]
        s22 = [round(float(s22_full[i]), 2) for i in idx]
        s12 = [round(float(s12_full[i]), 2) for i in idx]
        metrics["max_s21_db"] = round(float(np.max(s21_full)), 2)
        metrics["min_s21_db"] = round(float(np.min(s21_full)), 2)
    if net.noise is not None and bool(np.all(np.isfinite(net.noise.nfmin_db))):
        metrics["nfmin_min_db"] = round(float(np.min(net.noise.nfmin_db)), 2)
    return {
        "filename": filename,
        "origin": origin,
        "title_key": title_key,
        "desc_key": desc_key,
        "n_ports": net.n_ports,
        "n_freqs": net.n_freqs,
        "f_min_ghz": round(float(net.freq_hz[0] / 1e9), 3),
        "f_max_ghz": round(float(net.freq_hz[-1] / 1e9), 3),
        "has_noise": net.noise is not None,
        "freq_ghz": freq_ghz,
        "s11_db": s11,
        "s21_db": s21,
        "s22_db": s22,
        "s12_db": s12,
        "metrics": metrics,
    }


def build_showcase_payload(ds_svc: DatasetCatalogService) -> dict[str, Any]:
    specs = [
        ("data_ring_slot.s2p", "vna_measurement", "qs_ring_t", "qs_ring_d"),
        ("BFU520_05V0_010mA_NF_SP.s2p", "vna_measurement", "qs_bfu_t", "qs_bfu_d"),
        ("Agilent_E5071B.s4p", "vna_measurement", "qs_vna_t", "qs_vna_d"),
    ]
    items: list[dict[str, Any]] = []
    for filename, origin, title_key, desc_key in specs:
        try:
            p = ds_svc.resolve_dataset_file(filename)
            net = load_touchstone(p)
        except (ValueError, FileNotFoundError, TouchstoneLoadError):
            continue
        items.append(_network_to_showcase_item(net, filename, origin, title_key, desc_key))
    if not items:
        demos = _builtin_demo_networks()
        for filename, origin, title_key, desc_key in _BUILTIN_SPECS:
            items.append(
                _network_to_showcase_item(demos[filename], filename, origin, title_key, desc_key)
            )
    return {"items": items}
