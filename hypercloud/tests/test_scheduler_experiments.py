import pytest

from hypercloud_ai.experiments import ExperimentSpec, register_experiment
from hypercloud_ai.ledger import ResearchLedger
from hypercloud_ai.scheduler import JobRequirements, Worker, eligible_workers


def test_scheduler_selects_healthy_cpu_workers_only():
    workers = [
        Worker("x86-small", "x86_64", 4, 8_000, 10_000),
        Worker("arm-large", "aarch64", 16, 64_000, 100_000),
        Worker("gpu-worker", "x86_64", 32, 128_000, 100_000,
               accelerator_execution=True),
        Worker("unhealthy", "x86_64", 64, 128_000, 100_000, healthy=False),
    ]
    selected = eligible_workers(
        workers, JobRequirements(min_cpus=4, min_memory_bytes=4_000)
    )
    assert [w.worker_id for w in selected] == ["arm-large", "x86-small"]


def test_scheduler_rejects_insufficient_resources():
    workers = [Worker("tiny", "arm64", 2, 512, 512)]
    assert eligible_workers(
        workers, JobRequirements(min_cpus=4, min_memory_bytes=1024)
    ) == []


def test_experiment_registration_is_durable(tmp_path):
    ledger = ResearchLedger(tmp_path / "research.sqlite3")
    spec = ExperimentSpec(
        title="Compare quantized model throughput",
        hypothesis="A smaller quantized model has lower memory use.",
        method="Run fixed prompt set and record tokens per second.",
        model_id="example/model",
        model_revision="abc123",
    )
    item_id = register_experiment(ledger, spec)
    item = ledger.search("quantized")[0]
    assert item["id"] == item_id
    assert item["source_revision"] == "abc123"
    assert item["metadata"]["cpu_only"] is True


def test_experiment_rejects_gpu_execution():
    spec = ExperimentSpec(
        title="bad", hypothesis="bad", method="bad", cpu_only=False
    )
    with pytest.raises(ValueError):
        spec.validate()


def test_experiment_enforces_runtime_budget():
    spec = ExperimentSpec(
        title="bad", hypothesis="bad", method="bad", max_runtime_seconds=99999
    )
    with pytest.raises(ValueError):
        spec.validate()
