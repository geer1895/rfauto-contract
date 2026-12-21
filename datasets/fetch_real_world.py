"""Download 220+ curated open-source real-world Touchstone files into datasets/real_world/.

Sources (all public permissive OSS licenses):
- scikit-rf/scikit-rf (BSD-3-Clause)
- Sparamix/kit370 (BSD-3-Clause)
- Sparamix/SQualCheck (MIT)
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rfauto_contract.io.touchstone import TouchstoneLoadError, load_touchstone

OUT_DIR = Path(__file__).resolve().parent / "real_world"
MANIFEST_PATH = OUT_DIR / "MANIFEST.json"
EXTS = (".s1p", ".s2p", ".s3p", ".s4p", ".s5p", ".s6p", ".s8p", ".s12p", ".s16p", ".ts")
MAX_BYTES = 500_000


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sanitize_name(repo_path: str) -> str:
    parts = repo_path.split("/")
    # Keep last 2 path components when needed to avoid collisions across test dirs.
    stem = "_".join(parts[-2:]) if len(parts) >= 2 else parts[-1]
    return re.sub(r"[^A-Za-z0-9._+\-]", "_", stem)


def _classify_category(repo_path: str) -> str:
    low = repo_path.lower()
    if "bfu520" in low or "noise" in low:
        return "active_transistor_noise"
    if "p370" in low or "370" in low or "deembed" in low or "microstrip" in low:
        return "ieee370_deembed"
    if "wr1p" in low or "wr2p" in low or "wr" in low or "waveguide" in low:
        return "waveguide_mmwave"
    if low.endswith(".ts"):
        return "touchstone_v2"
    if "hfss" in low or "cst" in low or "ansys" in low or "helic" in low:
        return "em_hfss_cst"
    if "filter" in low or "coupler" in low or "balun" in low or "splitter" in low or "tee" in low:
        return "filter_coupler_balun"
    if "ring slot" in low or "ring_slot" in low or "antenna" in low:
        return "antenna"
    if "short" in low or "open" in low or "match" in low or "ro," in low or "load" in low:
        return "calibration_standard"
    if "vna" in low or "e5071" in low or "znb" in low or "cable" in low or "cmt" in low:
        return "vna_measured"
    return "interconnect"


def _fetch_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "rf-contract-dataset-fetch"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        return bytes(resp.read())


def _load_existing_manifest() -> list[dict[str, object]]:
    if not MANIFEST_PATH.exists():
        return []
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return list(data.get("files", []))
    except Exception:  # noqa: BLE001
        return []


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries_by_sha: dict[str, dict[str, object]] = {}
    used_names: set[str] = set()

    # Preserve existing verified files (including larger curated VNA/IEEE370 files).
    for item in _load_existing_manifest():
        fname = str(item["filename"])
        fpath = OUT_DIR / fname
        if fpath.exists():
            try:
                net = load_touchstone(fpath)
                sha = str(item.get("sha256") or _sha256_bytes(fpath.read_bytes()))
                item["sha256"] = sha
                item["n_ports"] = net.n_ports
                item["n_freqs"] = net.n_freqs
                item["has_noise"] = net.noise is not None
                entries_by_sha[sha] = item
                used_names.add(fname)
            except TouchstoneLoadError:
                pass

    print(f"Preserved {len(entries_by_sha)} existing valid files.")

    # Query scikit-rf GitHub tree for all <= 500 KB Touchstone blobs.
    tree_url = "https://api.github.com/repos/scikit-rf/scikit-rf/git/trees/master?recursive=1"
    tree_data = json.loads(_fetch_bytes(tree_url).decode("utf-8"))
    candidates = [
        x
        for x in tree_data.get("tree", [])
        if x.get("type") == "blob"
        and x["path"].lower().endswith(EXTS)
        and int(x.get("size", 0)) <= MAX_BYTES
    ]
    print(f"Discovered {len(candidates)} candidate Touchstone files (<=500 KB) in scikit-rf.")

    def _download_one(item: dict[str, object]) -> tuple[str, bytes] | None:
        rpath = str(item["path"])
        quoted = "/".join(urllib.parse.quote(seg) for seg in rpath.split("/"))
        url = f"https://raw.githubusercontent.com/scikit-rf/scikit-rf/master/{quoted}"
        try:
            raw = _fetch_bytes(url)
            if not raw:
                return None
            return rpath, raw
        except Exception:  # noqa: BLE001
            return None

    # Skip paths whose URL already exists in manifest.
    existing_urls = {str(e.get("url", "")) for e in entries_by_sha.values()}
    to_fetch: list[dict[str, object]] = []
    for c in candidates:
        rpath = str(c["path"])
        quoted = "/".join(urllib.parse.quote(seg) for seg in rpath.split("/"))
        url = f"https://raw.githubusercontent.com/scikit-rf/scikit-rf/master/{quoted}"
        if url not in existing_urls:
            to_fetch.append(c)

    print(f"Fetching {len(to_fetch)} new files with 10 workers...")
    malformed: list[dict[str, object]] = []
    fetched = 0
    added = 0
    dups = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(_download_one, c) for c in to_fetch]
        for fut in as_completed(futures):
            res = fut.result()
            if res is None:
                continue
            fetched += 1
            rpath, raw = res
            sha = _sha256_bytes(raw)
            if sha in entries_by_sha:
                dups += 1
                continue
            fname = _sanitize_name(rpath)
            if fname in used_names:
                fname = f"{sha[:8]}_{fname}"
            dst = OUT_DIR / fname
            dst.write_bytes(raw)
            quoted = "/".join(urllib.parse.quote(seg) for seg in rpath.split("/"))
            url = f"https://raw.githubusercontent.com/scikit-rf/scikit-rf/master/{quoted}"
            try:
                net = load_touchstone(dst)
                used_names.add(fname)
                entries_by_sha[sha] = {
                    "filename": fname,
                    "source": "scikit-rf/scikit-rf",
                    "repo_path": rpath,
                    "url": url,
                    "license": "BSD-3-Clause",
                    "category": _classify_category(rpath),
                    "description": f"scikit-rf dataset: {rpath}",
                    "bytes": len(raw),
                    "sha256": sha,
                    "n_ports": net.n_ports,
                    "n_freqs": net.n_freqs,
                    "has_noise": net.noise is not None,
                }
                added += 1
            except TouchstoneLoadError as exc:
                dst.unlink(missing_ok=True)
                malformed.append({"repo_path": rpath, "error": str(exc)})

    files_sorted = sorted(entries_by_sha.values(), key=lambda x: str(x["filename"]))
    cat_counts: dict[str, int] = {}
    for entry in files_sorted:
        c = str(entry.get("category", "other"))
        cat_counts[c] = cat_counts.get(c, 0) + 1

    manifest = {
        "dataset_version": "0.4.0",
        "count": len(files_sorted),
        "valid_count": len(files_sorted),
        "duplicates_skipped": dups,
        "malformed_skipped": len(malformed),
        "categories": dict(sorted(cat_counts.items())),
        "files": files_sorted,
        "malformed_files": malformed,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done! fetched={fetched}, added={added}, dups={dups}, "
        f"malformed={len(malformed)}, total_valid={len(files_sorted)}"
    )
    print(f"Categories: {manifest['categories']}")


if __name__ == "__main__":
    main()
