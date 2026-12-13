"""Run dirs and the metrics log. Runs live OUTSIDE git, under $BASIC_UNITS_RUNS
(default ~/devel/basic-units/runs), one dir per run: <utc>-<name>-s<seed>-<random>/."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def runs_root() -> Path:
    default = Path.home() / "devel" / "basic-units" / "runs"
    return Path(os.environ.get("BASIC_UNITS_RUNS") or default).expanduser()


def new_run_dir(name: str, seed: int) -> Path:
    """Create and return a fresh run dir. The random suffix keeps parallel runs apart."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:40] or "run"
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run = runs_root() / f"{stamp}-{slug}-s{seed}-{uuid.uuid4().hex[:6]}"
    run.mkdir(parents=True)
    return run


class MetricsLog:
    """Append-only JSON lines, one object per logged step. Each row reaches the file as it is
    written, so a run that dies keeps what it logged. Refuses to open an existing file."""

    def __init__(self, path: Path):
        self._file = open(path, "x", buffering=1, encoding="utf-8")

    def write(self, step: int, **values) -> None:
        """Values may be plain Python, numpy or torch. NaN is kept, so divergence shows."""
        self._file.write(json.dumps({"step": step, **values}, default=lambda v: v.tolist()) + "\n")

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> MetricsLog:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
