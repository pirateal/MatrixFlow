import json

import pytest

from hypercloud_ai.assistant import ResearchAssistant
from hypercloud_ai.ledger import ResearchLedger
from hypercloud_ai.runtime import LocalChatClient


class FakeClient:
    def __init__(self):
        self.calls = 0

    def chat(self, messages, *, tools=None, model="local-model"):
        self.calls += 1
        if self.calls == 1:
            return {"tool_calls": [{
                "id": "call-1",
                "function": {
                    "name": "record_research_note",
                    "arguments": json.dumps({
                        "title": "Initial discovery",
                        "body": "A test note stored by the assistant."
                    })
                }
            }]}
        return {"content": "I saved the research note."}


def test_assistant_can_use_bounded_memory_tool(tmp_path):
    ledger = ResearchLedger(tmp_path / "memory.sqlite3")
    assistant = ResearchAssistant(FakeClient(), ledger)
    assert assistant.respond("Save this discovery.") == "I saved the research note."
    assert ledger.search("Initial discovery")


def test_local_model_client_rejects_remote_by_default():
    with pytest.raises(ValueError):
        LocalChatClient("http://192.168.1.20:8080/v1")


def test_local_model_client_accepts_loopback():
    LocalChatClient("http://127.0.0.1:8080/v1")
