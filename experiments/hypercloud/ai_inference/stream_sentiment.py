"""Bounded-memory, standard-library streaming sentiment baseline.

This is a deterministic engineering fixture for the HyperCloud agent-collaboration
experiment, not a production NLP model. It reads incrementally and emits JSONL.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterator, TextIO

_POSITIVE = {"good", "great", "excellent", "happy", "love", "success", "useful", "safe", "fast", "clear"}
_NEGATIVE = {"bad", "poor", "terrible", "sad", "hate", "failure", "broken", "unsafe", "slow", "error"}
_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def iter_sentences(stream: TextIO, chunk_chars: int = 65536,
                   max_sentence_chars: int = 8192) -> Iterator[str]:
    """Yield sentence fragments without reading the whole input into memory.

    Oversized individual sentences are emitted as bounded fragments. This avoids
    an adversarial no-punctuation line growing the carry buffer without limit.
    """
    if chunk_chars < 1 or max_sentence_chars < 1:
        raise ValueError("chunk_chars and max_sentence_chars must be positive")
    carry = ""
    while True:
        chunk = stream.read(chunk_chars)
        if not chunk:
            break
        parts = _BOUNDARY.split(carry + chunk)
        carry = parts.pop()
        for part in parts:
            sentence = part.strip()
            if sentence:
                while len(sentence) > max_sentence_chars:
                    yield sentence[:max_sentence_chars]
                    sentence = sentence[max_sentence_chars:]
                if sentence:
                    yield sentence
        while len(carry) > max_sentence_chars:
            yield carry[:max_sentence_chars]
            carry = carry[max_sentence_chars:]
    tail = carry.strip()
    while tail:
        yield tail[:max_sentence_chars]
        tail = tail[max_sentence_chars:].strip()


def score_sentence(sentence: str) -> dict[str, object]:
    words = re.findall(r"[A-Za-z']+", sentence.lower())
    positive = sum(word in _POSITIVE for word in words)
    negative = sum(word in _NEGATIVE for word in words)
    total = positive + negative
    label = "neutral" if total == 0 or positive == negative else (
        "positive" if positive > negative else "negative"
    )
    return {
        "sentence": sentence,
        "label": label,
        "positive_hits": positive,
        "negative_hits": negative,
        "matched_words": total,
        "word_count": len(words),
    }


def analyze_file(path: Path, output: TextIO, *, chunk_chars: int = 65536,
                 max_sentence_chars: int = 8192) -> int:
    count = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as source:
        for sentence in iter_sentences(source, chunk_chars, max_sentence_chars):
            output.write(json.dumps(score_sentence(sentence), ensure_ascii=False) + "\n")
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--chunk-chars", type=int, default=65536)
    parser.add_argument("--max-sentence-chars", type=int, default=8192)
    args = parser.parse_args(argv)
    try:
        count = analyze_file(args.input, sys.stdout, chunk_chars=args.chunk_chars,
                             max_sentence_chars=args.max_sentence_chars)
    except (OSError, ValueError) as exc:
        print(f"stream_sentiment: {exc}", file=sys.stderr)
        return 2
    print(f"processed_sentences={count}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
