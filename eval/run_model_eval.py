from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from openai import OpenAI

REQUIRED_KEYS = {"answer", "citations", "confidence"}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round((p / 100.0) * (len(ordered) - 1)))
    return ordered[idx]


def parse_json_payload(raw: str) -> dict | None:
    text = raw.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.startswith("```")]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not REQUIRED_KEYS.issubset(data.keys()):
        return None
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MLX server on held-out test.jsonl")
    parser.add_argument("--data", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("eval/baseline_metrics.json"))
    parser.add_argument("--label", type=str, default="base_qwen3_4b_4bit")
    parser.add_argument("--base-url", type=str, default=os.getenv("LLM_BASE_URL", "http://localhost:8080/v1"))
    parser.add_argument("--model", type=str, default=os.getenv("LLM_MODEL", "default_model"))
    parser.add_argument("--limit", type=int, default=0, help="0 = evaluate all rows")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        rows = rows[: args.limit]

    client = OpenAI(base_url=args.base_url, api_key=os.getenv("LLM_API_KEY", "local-mlx"))

    json_valid = 0
    citation_exact = 0
    abstention_total = 0
    abstention_correct = 0
    latencies_ms: list[float] = []
    prompt_tokens_total = 0
    completion_tokens_total = 0

    for idx, row in enumerate(rows, start=1):
        messages = row["messages"][:2]  # system + user only
        expected = json.loads(row["messages"][2]["content"])

        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=args.model,
            messages=messages,
            temperature=0.0,
            max_tokens=256,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        usage = resp.usage
        if usage:
            prompt_tokens_total += usage.prompt_tokens
            completion_tokens_total += usage.completion_tokens

        raw_output = resp.choices[0].message.content or ""
        parsed = parse_json_payload(raw_output)

        if parsed is not None:
            json_valid += 1
            if parsed.get("citations") == expected.get("citations"):
                citation_exact += 1

        if expected.get("confidence") == "low":
            abstention_total += 1
            if parsed is not None and parsed.get("confidence") == "low":
                abstention_correct += 1

        if idx % 10 == 0 or idx == len(rows):
            print(f"[{idx}/{len(rows)}] evaluated...")

    total_time_s = sum(latencies_ms) / 1000.0
    n = len(rows)
    metrics = {
        "label": args.label,
        "samples": n,
        "json_valid_pct": round((json_valid / n) * 100, 1) if n else 0.0,
        "exact_citation_pct": round((citation_exact / n) * 100, 1) if n else 0.0,
        "abstention_acc_pct": (
            round((abstention_correct / abstention_total) * 100, 1)
            if abstention_total
            else 0.0
        ),
        "avg_prompt_tokens": round(prompt_tokens_total / n, 1) if n else 0.0,
        "avg_completion_tokens": round(completion_tokens_total / n, 1) if n else 0.0,
        "tokens_per_sec": round(completion_tokens_total / total_time_s, 1) if total_time_s > 0 else 0.0,
        "p50_ms": round(percentile(latencies_ms, 50), 1),
        "p95_ms": round(percentile(latencies_ms, 95), 1),
        "mean_ms": round(statistics.mean(latencies_ms), 1) if latencies_ms else 0.0,
        "est_cost_per_1k_usd": 0.0,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved metrics to {args.out}:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
