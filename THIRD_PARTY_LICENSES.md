# Third-Party Licenses & Dataset Attribution

`rfauto-contract` itself is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
None of the bundled code or datasets carry GPL or AGPL copyleft terms.

## 1. Real-World Open-Source Touchstone Corpus (`datasets/real_world/`, 241 files)

Per-file source provenance, SHA-256 digests, and download URLs are recorded in [`datasets/real_world/MANIFEST.json`](datasets/real_world/MANIFEST.json).

| Upstream Source | License | File Count | Contents |
| :--- | :--- | ---: | :--- |
| `scikit-rf/scikit-rf` | BSD-3-Clause | 234 | Real VNA measurements, filters, interconnects, transistors (with noise blocks), antennas, couplers, and calibration standards |
| `scikit-rf` bundled data | BSD-3-Clause | 3 | Reference Touchstone test artifacts shipped with `scikit-rf` |
| `Sparamix/kit370` | BSD-3-Clause | 2 | IEEE Std 370-2020 style microstrip reference interconnects |
| `Sparamix/SQualCheck` | MIT | 2 | 4-port differential interconnect cables (`CABLE1` RX/TX) |

All upstream BSD-3-Clause and MIT attribution notices remain with their respective files' origins in `MANIFEST.json`.

## 2. Analytical Physics Benchmark Corpus (`datasets/physics_corpus/`, 2,340 files)

All 2,340 files under `datasets/physics_corpus/` (2,220 `verified_physics_corpus` + 120 `adversarial_control`) are **100% synthetically generated** from exact closed-form microwave physics equations by [`datasets/build_physics_corpus.py`](datasets/build_physics_corpus.py). They are released under **Apache-2.0** alongside this repository and can be regenerated deterministically at any time.

## 3. Runtime Python Dependencies

Core runtime dependencies declared in [`pyproject.toml`](pyproject.toml) are all permissive open-source packages (`numpy`, `scipy`, `scikit-rf`, `pydantic`, `pyyaml`, `typer`, `rich`). Optional `mcp` extra is only imported when explicitly requested. The local Web Workbench and single-file HTML reporter use **zero external CDN assets** and system fonts only.
