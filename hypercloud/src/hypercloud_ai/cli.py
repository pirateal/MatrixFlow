"""Interactive terminal interface for a local HyperCloud research model."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .assistant import ResearchAssistant
from .ledger import ResearchLedger
from .runtime import LocalChatClient


def main() -> None:
    parser = argparse.ArgumentParser(description="HyperCloud CPU research assistant")
    parser.add_argument("--model-url", default=os.getenv(
        "HYPERCLOUD_MODEL_URL", "http://127.0.0.1:8080/v1"
    ))
    parser.add_argument("--memory", default=os.getenv(
        "HYPERCLOUD_MEMORY_DB", "./state/research.sqlite3"
    ))
    parser.add_argument("--allow-remote-model", action="store_true")
    args = parser.parse_args()

    client = LocalChatClient(args.model_url, allow_remote=args.allow_remote_model)
    assistant = ResearchAssistant(client, ResearchLedger(Path(args.memory)))
    print("HyperCloud research assistant. Type /exit to quit.")
    while True:
        try:
            question = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question.lower() in {"/exit", "/quit"}:
            break
        if not question:
            continue
        try:
            print("\nHyperCloud> " + assistant.respond(question))
        except Exception as exc:
            print(f"\nHyperCloud error: {exc}")


if __name__ == "__main__":
    main()
