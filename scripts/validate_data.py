from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path("data")
SPLITS = ["train.jsonl", "valid.jsonl", "test.jsonl"]
REQUIRED_KEYS = {"answer", "citations", "confidence"}
VALID_CONFIDENCE = {"high", "medium", "low"}


def validate_row(row: dict, split_name: str, line_num: int) -> None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError(f"{split_name}:{line_num}: expected exactly 3 messages")

    roles = [m.get("role") for m in messages]
    if roles != ["system", "user", "assistant"]:
        raise ValueError(f"{split_name}:{line_num}: invalid role sequence {roles}")

    assistant_raw = messages[2].get("content", "")
    parsed = json.loads(assistant_raw)
    if set(parsed.keys()) != REQUIRED_KEYS:
        raise ValueError(
            f"{split_name}:{line_num}: expected keys {REQUIRED_KEYS}, got {set(parsed.keys())}"
        )
    if not isinstance(parsed["answer"], str) or not parsed["answer"].strip():
        raise ValueError(f"{split_name}:{line_num}: answer must be a non-empty string")
    if not isinstance(parsed["citations"], list):
        raise ValueError(f"{split_name}:{line_num}: citations must be a list")
    if parsed["confidence"] not in VALID_CONFIDENCE:
        raise ValueError(f"{split_name}:{line_num}: invalid confidence {parsed['confidence']}")


def main() -> None:
    counts: dict[str, int] = {}
    for split in SPLITS:
        path = DATA_DIR / split
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset split: {path}")
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for idx, line in enumerate(lines, start=1):
            validate_row(json.loads(line), split, idx)
        counts[split] = len(lines)

    print(f"[OK] Dataset schema valid across all splits: {counts}")


if __name__ == "__main__":
    main()
