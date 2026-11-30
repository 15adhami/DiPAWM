from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class RunConfig:
    experiment_name: str = "experiment"
    env_id: str = ""
    seed: int = 0
    output_root: Path = Path("runs")
    artifact_root: Path = Path("artifacts")
    config_path: Path | None = None
    notes: str | None = None
    tags: list[str] = field(default_factory=list)

