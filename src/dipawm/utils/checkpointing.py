from __future__ import annotations

import json
from datetime import datetime, timezone
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CheckpointManifest:
    stage: str
    artifact_type: str
    artifact_id: str
    seed: int
    created_at: str
    env_id: str | None = None
    dataset_id: str | None = None
    git_commit: str | None = None
    config_path: str | None = None
    config_hash: str | None = None
    model_family: str | None = None
    policy_family: str | None = None
    optimizer_backend: str | None = None
    context_length: int | None = None
    prediction_horizon: int | None = None
    hidden_dim: int | None = None
    upstream_checkpoint_ids: list[str] = field(default_factory=list)
    normalization_artifact_ids: list[str] = field(default_factory=list)
    metrics_summary: dict[str, float] = field(default_factory=dict)

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> "CheckpointManifest":
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()
