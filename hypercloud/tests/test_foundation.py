from hypercloud_ai.ledger import ResearchLedger
from hypercloud_ai.resource_probe import inventory


def test_inventory_is_cpu_only():
    result = inventory(".")
    assert result["logical_cpu_count"] >= 1
    assert result["execution_policy"] == "cpu_only"
    assert result["accelerator_use"] == "disabled"
    assert result["storage_free_bytes"] >= 0


def test_ledger_persists_and_searches(tmp_path):
    path = tmp_path / "state" / "research.sqlite3"
    ledger = ResearchLedger(path)
    item_id = ledger.add(
        "hypothesis",
        "CPU inference benchmark",
        "Compare two quantized language models on ARM64.",
        source_uri="https://huggingface.co/",
        metadata={"target": "arm64"},
    )
    reopened = ResearchLedger(path)
    results = reopened.search("quantized")
    assert results[0]["id"] == item_id
    assert results[0]["metadata"]["target"] == "arm64"
