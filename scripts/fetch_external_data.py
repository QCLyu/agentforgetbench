#!/usr/bin/env python3
"""Download and checksum-verify non-vendored upstream datasets referenced by manifests.

AgentForgetBench ships lightweight manifests (IDs, hashes, adjudication labels)
for external conversational datasets so the repository stays compact and respects
upstream redistribution licenses:
  1. LongMemEval-S cleaned (MIT, pinned Hugging Face commit & SHA-256)
  2. Salesforce/ConvoMem (CC BY-NC 4.0, pinned Hugging Face commit)

Usage:
    python scripts/fetch_external_data.py --dataset longmemeval
    python scripts/fetch_external_data.py --dataset convomem
    python scripts/fetch_external_data.py --dataset all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LONGMEMEVAL_MANIFEST = ROOT / "benchmarks/native/longmemeval_knowledge_updates.json"
CONVOMEM_MANIFEST = ROOT / "benchmarks/native/convomem_sample_v1.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_longmemeval(dest_dir: Path) -> Path:
    meta = json.loads(LONGMEMEVAL_MANIFEST.read_text(encoding="utf-8"))["source"]
    url = meta["url"]
    expected = meta["sha256"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    out = dest_dir / "longmemeval_s_cleaned.json"
    if out.exists() and _sha256(out) == expected:
        print(f"OK (cached): {out} matches SHA-256 {expected[:16]}...")
        return out
    print(f"Downloading LongMemEval-S cleaned from {url} ...")
    urllib.request.urlretrieve(url, out)
    actual = _sha256(out)
    if actual != expected:
        out.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {out}: expected {expected}, got {actual}"
        )
    print(f"OK: downloaded and verified {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return out


def fetch_convomem(dest_dir: Path) -> Path:
    meta = json.loads(CONVOMEM_MANIFEST.read_text(encoding="utf-8"))
    dataset = meta["dataset"]
    revision = meta["revision"]
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Downloading Salesforce/ConvoMem requires `huggingface_hub`:\n"
            "  pip install huggingface_hub\n"
            f"  # Or clone https://huggingface.co/datasets/{dataset} at commit {revision}"
        ) from exc
    out = Path(
        snapshot_download(
            repo_id=dataset,
            repo_type="dataset",
            revision=revision,
            local_dir=str(dest_dir / "convomem"),
        )
    )
    print(f"OK: downloaded {dataset}@{revision} into {out}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("longmemeval", "convomem", "all"),
        default="longmemeval",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "data" / "external",
        help="Target directory for downloaded upstream files (gitignored)",
    )
    args = parser.parse_args(argv)
    if args.dataset in ("longmemeval", "all"):
        fetch_longmemeval(args.out_dir)
    if args.dataset in ("convomem", "all"):
        fetch_convomem(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
