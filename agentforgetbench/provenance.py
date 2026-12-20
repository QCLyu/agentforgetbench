"""Code/config provenance stamped into every result row.

Frozen result files are the evidence behind every table in the paper, so each
row records the commit it was produced by. `git_dirty` is the important field:
a dirty stamp means the row cannot be reproduced from any commit and must be
re-frozen before it is cited.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

from agentforgetbench import __version__

_ROOT = Path(__file__).resolve().parents[1]

# Paths whose contents can change a result. Docs and figures are excluded on
# purpose: editing the paper must not invalidate a freeze.
SOURCE_PATHS = ("agentforgetbench", "scripts", "configs", "tests", "pyproject.toml")

# Bump when a change alters metric semantics, so stale rows are detectable even
# when the git SHA is unavailable (e.g. an exported tarball).
METRICS_VERSION = "0.6.0"


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


@lru_cache(maxsize=1)
def code_provenance() -> dict:
    sha = _git("rev-parse", "HEAD")
    # Scoped to source: `git_dirty` answers "was the code that produced this row
    # committed?". Generated results are deliberately outside this scope, so a
    # freeze does not dirty itself. Untracked source must count as dirty:
    # otherwise a newly added adapter/test/config could affect a run without
    # belonging to the stamped commit.
    status = _git(
        "status",
        "--porcelain",
        "--untracked-files=normal",
        "--",
        *SOURCE_PATHS,
    )
    return {
        "forgetbench_version": __version__,
        "metrics_version": METRICS_VERSION,
        "git_sha": sha,
        # None means "could not determine", which is not the same as clean.
        "git_dirty": None if status is None else bool(status),
    }


def stamp(row: dict, *, config: str | None = None) -> dict:
    """Attach provenance to a result row in place."""
    row.update(code_provenance())
    if config is not None:
        row["config"] = config
    return row
