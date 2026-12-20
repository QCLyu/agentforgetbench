"""Transparent reading and checksum verification for plain and gzipped benchmark files."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any


def resolve_maybe_gz(path: str | Path) -> Path:
    """Resolve ``path``, falling back to ``<path>.gz`` (or uncompressed twin) if needed."""
    p = Path(path)
    if p.exists():
        return p
    if p.suffix != ".gz":
        gz = Path(f"{p}.gz")
        if gz.exists():
            return gz
    else:
        plain = p.with_suffix("")
        if plain.exists():
            return plain
    return p


def read_bytes_maybe_gz(path: str | Path) -> bytes:
    """Read raw bytes from ``path``, transparently decompressing ``.gz`` files."""
    resolved = resolve_maybe_gz(path)
    if resolved.suffix == ".gz":
        with gzip.open(resolved, "rb") as fh:
            return fh.read()
    return resolved.read_bytes()


def load_json_maybe_gz(path: str | Path) -> Any:
    """Load JSON from a plain ``.json`` or compressed ``.json.gz`` file."""
    return json.loads(read_bytes_maybe_gz(path).decode("utf-8"))


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of the on-disk file bytes."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_uncompressed(path: str | Path) -> str:
    """Return the SHA-256 hex digest of the uncompressed payload (transparently handles ``.gz``)."""
    h = hashlib.sha256()
    resolved = resolve_maybe_gz(path)
    if resolved.suffix == ".gz":
        with gzip.open(resolved, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    else:
        with resolved.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()
