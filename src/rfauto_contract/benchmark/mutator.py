"""Deterministic anti-contamination L1 RF benchmark task card mutator."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import yaml

from rfauto_contract.core.models import ContractSpec
from rfauto_contract.engine.runner import ContractRunner

_SUPPORTED = ("bandpass_filter", "matching_rc", "small_antenna", "lna_stage")


def _build_candidate(proto: str, rng: random.Random, idx: int, seed: int) -> dict[str, Any]:
    task_id = f"l1_{proto}_s{seed}_{idx:03d}"
    if proto == "bandpass_filter":
        f0 = round(rng.uniform(1.13, 11.87), 3)
        fbw = round(rng.uniform(0.04, 0.13), 3)
        bw = f0 * fbw
        fl = round(f0 - 0.5 * bw, 3)
        fh = round(f0 + 0.5 * bw, 3)
        order = rng.choice([3, 4, 5])
        qu = round(rng.uniform(120.0, 320.0), 1)
        return {
            "schema_version": "0.1",
            "name": f"Mutated BPF {f0} GHz (FBW {fbw*100:.1f}%)",
            "benchmark": {
                "task_id": task_id,
                "tier": "L1",
                "prototype_family": proto,
                "mutation_seed": seed,
                "difficulty": "medium",
            },
            "device": {
                "passive": True,
                "reciprocal": True,
                "num_ports": 2,
                "topology_class": "filter",
            },
            "bounds": {
                "cohn_filter_loss": {
                    "order": order,
                    "prototype": "chebyshev",
                    "ripple_db": 0.1,
                    "f_low": f"{fl} GHz",
                    "f_high": f"{fh} GHz",
                    "estimated_qu": qu,
                }
            },
            "specs": [
                {
                    "id": "passband_il",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": [f"{fl} GHz", f"{fh} GHz"],
                    "op": ">=",
                    "limit": "-3.0 dB",
                },
                {
                    "id": "passband_rl",
                    "metric": "s_db",
                    "port_out": 1,
                    "port_in": 1,
                    "band": [f"{fl} GHz", f"{fh} GHz"],
                    "op": "<=",
                    "limit": "-12.0 dB",
                },
            ],
        }

    if proto == "matching_rc":
        f0 = round(rng.uniform(1.2, 6.4), 3)
        bw = round(rng.uniform(0.25, 0.9), 3)
        fl = round(max(0.2, f0 - 0.5 * bw), 3)
        fh = round(f0 + 0.5 * bw, 3)
        r_ohm = round(rng.uniform(22.0, 95.0), 1)
        c_pf = round(rng.uniform(0.6, 2.5), 2)
        # Compute physically feasible target RL with 3 dB headroom over Bode-Fano limit.
        bf_rl = 20.0 * math.log10(
            math.exp(-math.pi / (2.0 * math.pi * (fh - fl) * 1e9 * r_ohm * c_pf * 1e-12))
        )
        target_rl = round(min(-4.0, bf_rl + 3.0), 2)
        return {
            "schema_version": "0.1",
            "name": f"Mutated RC Match {f0} GHz ({r_ohm} Ohm || {c_pf} pF)",
            "benchmark": {
                "task_id": task_id,
                "tier": "L1",
                "prototype_family": proto,
                "mutation_seed": seed,
            },
            "device": {
                "passive": True,
                "reciprocal": True,
                "num_ports": 2,
                "topology_class": "matching",
            },
            "bounds": {
                "bode_fano_canonical": {
                    "load_type": "parallel_rc",
                    "r_ohm": r_ohm,
                    "c": f"{c_pf} pF",
                    "f_low": f"{fl} GHz",
                    "f_high": f"{fh} GHz",
                    "matching_network_lossless": True,
                    "target_s11_db": target_rl,
                }
            },
            "specs": [
                {
                    "id": "match_rl",
                    "metric": "s_db",
                    "port_out": 1,
                    "port_in": 1,
                    "band": [f"{fl} GHz", f"{fh} GHz"],
                    "op": "<=",
                    "limit": f"{target_rl} dB",
                }
            ],
        }

    if proto == "small_antenna":
        f0 = round(rng.uniform(0.78, 3.35), 3)
        r_mm = round(rng.uniform(6.5, 16.0), 1)
        return {
            "schema_version": "0.1",
            "name": f"Mutated ESA {f0} GHz (r={r_mm} mm)",
            "benchmark": {
                "task_id": task_id,
                "tier": "L1",
                "prototype_family": proto,
                "mutation_seed": seed,
            },
            "device": {
                "passive": True,
                "reciprocal": True,
                "num_ports": 1,
                "topology_class": "antenna",
            },
            "bounds": {
                "chu_harrington": {
                    "f0": f"{f0} GHz",
                    "enclosing_sphere_radius": f"{r_mm} mm",
                    "ground_plane_mode": "full_chassis_included",
                    "min_radiation_efficiency": 0.85,
                    "matching_stages": "multi_stage",
                    "target_s11_db": -9.54,
                    "target_fbw": 0.05,
                }
            },
            "specs": [
                {
                    "id": "ant_rl",
                    "metric": "s_db",
                    "port_out": 1,
                    "port_in": 1,
                    "band": [f"{round(f0 * 0.98, 3)} GHz", f"{round(f0 * 1.02, 3)} GHz"],
                    "op": "<=",
                    "limit": "-9.54 dB",
                }
            ],
        }

    if proto == "lna_stage":
        f0 = round(rng.uniform(1.4, 9.5), 3)
        bw = round(rng.uniform(0.2, 0.8), 3)
        fl = round(f0 - 0.5 * bw, 3)
        fh = round(f0 + 0.5 * bw, 3)
        pre_loss = round(rng.uniform(0.3, 1.1), 2)
        lna_nf = round(rng.uniform(0.6, 1.8), 2)
        tgt_nf = round(pre_loss + lna_nf + 0.5, 2)
        return {
            "schema_version": "0.1",
            "name": f"Mutated LNA {f0} GHz",
            "benchmark": {
                "task_id": task_id,
                "tier": "L1",
                "prototype_family": proto,
                "mutation_seed": seed,
            },
            "device": {
                "passive": False,
                "reciprocal": False,
                "num_ports": 2,
                "topology_class": "lna",
            },
            "bounds": {
                "friis_noise": {
                    "pre_loss_db": pre_loss,
                    "stage1_nf_min_db": lna_nf,
                    "target_system_nf_db": tgt_nf,
                }
            },
            "specs": [
                {
                    "id": "gain",
                    "metric": "s_db",
                    "port_out": 2,
                    "port_in": 1,
                    "band": [f"{fl} GHz", f"{fh} GHz"],
                    "op": ">=",
                    "limit": "12.0 dB",
                }
            ],
        }

    raise ValueError(f"Unsupported prototype {proto!r}. Choose from: {', '.join(_SUPPORTED)}")


def mutate_l1_tasks(
    prototype: str,
    *,
    count: int = 5,
    seed: int = 42,
    out_dir: Path | None = None,
) -> list[tuple[str, str]]:
    """Generate `count` physically feasible mutated L1 task cards screened by RF-Bounds."""
    if count <= 0:
        raise ValueError(f"count must be >= 1, got {count!r}")
    proto = prototype.strip().lower()
    if proto not in _SUPPORTED:
        raise ValueError(
            f"Unsupported prototype {prototype!r}. Choose from: {', '.join(_SUPPORTED)}"
        )
    rng = random.Random(seed)
    runner = ContractRunner()
    generated: list[tuple[str, str]] = []
    attempts = 0
    while len(generated) < count and attempts < count * 10:
        attempts += 1
        doc = _build_candidate(proto, rng, len(generated) + 1, seed)
        spec = ContractSpec.model_validate(doc)
        report = runner.run_in_memory(spec, bounds_only=True)
        if report.exit_code != 0:
            continue
        task_id = str(doc["benchmark"]["task_id"])
        yml = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
        generated.append((task_id, yml))
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{task_id}.yaml").write_text(yml, encoding="utf-8")
    return generated
