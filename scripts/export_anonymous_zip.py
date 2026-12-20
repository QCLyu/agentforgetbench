#!/usr/bin/env python3
"""Export an anonymous supplementary ZIP archive suitable for double-blind review.

Excludes VCS metadata, caches, virtualenvs, and local scratch files, and fails
fast if any personal absolute path or secret-like credential pattern is found.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "data",
    "dist",
    "build",
    "agentforgetbench.egg-info",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".DS_Store"}
TEXT_SUFFIXES = {".py", ".md", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".txt", ".sha256", ".patch"}

FORBIDDEN_PATTERNS = [
    ("personal_home_path", re.compile(r"/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("gh_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
]


def iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if p.name == ".DS_Store" or p.suffix in EXCLUDE_SUFFIXES:
            continue
        files.append(p)
    return files


def audit_anonymity(root: Path, files: list[Path]) -> list[str]:
    issues: list[str] = []
    for p in files:
        if p.suffix not in TEXT_SUFFIXES and p.name not in {"LICENSE", "NOTICE"}:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        rel = p.relative_to(root)
        for label, pat in FORBIDDEN_PATTERNS:
            if p.name == "export_anonymous_zip.py":
                continue
            m = pat.search(text)
            if m:
                issues.append(f"{rel}: matched {label} ({m.group(0)[:32]}...)")
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/tmp/agentforgetbench-anonymous.zip"),
        help="Destination ZIP path",
    )
    args = parser.parse_args(argv)

    files = iter_files(ROOT)
    issues = audit_anonymity(ROOT, files)
    if issues:
        print("Anonymity/hygiene audit FAILED:", file=sys.stderr)
        for issue in issues[:25]:
            print(f"  - {issue}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            arcname = (Path("agentforgetbench") / p.relative_to(ROOT)).as_posix()
            if p.suffix in TEXT_SUFFIXES or p.name in {"LICENSE", "NOTICE"}:
                text = p.read_text(encoding="utf-8", errors="ignore")
                text = text.replace(
                    "https://github.com/QCLyu/agentforgetbench",
                    "<ANONYMOUS_REPOSITORY_URL>",
                ).replace("github.com/QCLyu/agentforgetbench", "<ANONYMOUS_REPOSITORY_URL>")
                zf.writestr(arcname, text.encode("utf-8"))
            else:
                zf.write(p, arcname)

    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"OK: exported {len(files)} files to {args.out} ({size_mb:.2f} MB), 0 hygiene violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
