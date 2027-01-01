"""Research experiment planning and durable lifecycle records."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .ledger import ResearchLedger


@dataclass(frozen=True)
class ExperimentSpec:
    title: str
    hypothesis: str
    method: str
    model_id: str | None = None
    model_revision: str | None = None
    max_runtime_seconds: int = 300
    max_memory_mb: int = 2048
    max_output_bytes: int = 1_000_000
    cpu_only: bool = True

    def validate(self) -> None:
        if not self.title.strip() or not self.hypothesis.strip() or not self.method.strip():
            raise ValueError("title, hypothesis and method are required")
        if not 1 <= self.max_runtime_seconds <= 3600:
            raise ValueError("runtime budget must be between 1 and 3600 seconds")
        if not 128 <= self.max_memory_mb <= 65536:
            raise ValueError("memory budget must be between 128 and 65536 MB")
        if not 1024 <= self.max_output_bytes <= 10_000_000:
            raise ValueError("output budget must be between 1024 and 10000000 bytes")
        if not self.cpu_only:
            raise ValueError("HyperCloud experiments must be CPU-only")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def register_experiment(ledger: ResearchLedger, spec: ExperimentSpec) -> int:
    """Register a proposed experiment; registration never executes its method."""
    payload = spec.to_dict()
    return ledger.add(
        "experiment_proposal",
        spec.title,
        spec.hypothesis + "\n\nMethod: " + spec.method,
        source_uri=(
            "https://huggingface.co/" + spec.model_id
            if spec.model_id else None
        ),
        source_revision=spec.model_revision,
        metadata=payload,
    )
