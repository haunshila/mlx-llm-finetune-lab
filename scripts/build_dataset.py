from __future__ import annotations

import json
import random
from pathlib import Path

DATA_DIR = Path("data")
SYSTEM_PROMPT = (
    "Answer strictly from context. Return JSON with keys: "
    "answer, citations, confidence."
)

# Grounded domain pairs mirroring Day 1 enterprise RAG corpus topics
GROUNDED_TEMPLATES = [
    ("owasp_llm01", "Prompt Injection", "Prompt injection occurs when untrusted input alters model behavior or bypasses system instructions.", "What causes prompt injection?", "Prompt injection occurs when untrusted input alters model behavior or bypasses system instructions."),
    ("owasp_llm02", "Sensitive Information Disclosure", "Restrict sensitive data using pre-retrieval RBAC filters so unauthorized roles never receive restricted chunks.", "How should sensitive data leakage be prevented in RAG?", "Use pre-retrieval RBAC filters so unauthorized roles never receive restricted chunks."),
    ("owasp_llm03", "Excessive Agency", "Grant LLM agents the minimum required permissions and require human approval for destructive actions.", "How do you mitigate excessive agency?", "Grant the minimum required permissions and require human approval for destructive actions."),
    ("owasp_llm04", "Supply Chain", "Pin model revisions, verify checksums, and audit third-party dependencies before production deployment.", "What controls reduce LLM supply chain risk?", "Pin model revisions, verify checksums, and audit third-party dependencies before deployment."),
    ("owasp_llm05", "Data Poisoning", "Validate ingestion manifests and review fine-tuning datasets before updating production indexes or adapters.", "How can teams defend against data poisoning?", "Validate ingestion manifests and review fine-tuning datasets before updating production artifacts."),
    ("owasp_llm06", "Unbounded Consumption", "Apply max token caps, gateway rate limits, and response caching to prevent cost spikes.", "How do you prevent unbounded LLM consumption?", "Apply max token caps, gateway rate limits, and response caching."),
    ("owasp_llm07", "Misinformation", "Use low temperature, mandatory inline citations, and reranker confidence thresholds to curb hallucinations.", "How can RAG systems reduce misinformation?", "Use low temperature, mandatory inline citations, and reranker confidence thresholds."),
    ("owasp_llm08", "Hidden Context Exposure", "Never store raw secrets or internal credentials inside indexed document payloads or system prompts.", "What should be excluded from indexed RAG payloads?", "Raw secrets and internal credentials should never be stored in indexed payloads or system prompts."),
    ("owasp_llm09", "Vector Weaknesses", "Enforce tenant and role metadata pre-filtering inside the vector database query.", "How do you mitigate vector database cross-tenant leakage?", "Enforce tenant and role metadata pre-filtering inside the vector database query."),
    ("owasp_llm10", "Improper Output Handling", "Validate and sanitize LLM outputs before passing them to SQL, shell commands, or browser DOMs.", "Why sanitize LLM outputs before downstream execution?", "Validate and sanitize LLM outputs before passing them to SQL, shell commands, or browser DOMs."),
    ("eng_fastapi_oauth2_jwt", "OAuth2 JWT", "Extract verified user roles from the signed JWT bearer token at the API gateway layer.", "Where should user roles be extracted in FastAPI?", "Extract verified user roles from the signed JWT bearer token at the API gateway layer."),
    ("eng_fastapi_middleware", "Middleware", "HTTP middleware measures per-request latency by recording timestamps before and after call_next.", "How does FastAPI middleware measure latency?", "Record timestamps before and after call_next in HTTP middleware."),
    ("eng_fastapi_deploy_docker", "Docker", "Use a single server process per container when scaling replicas with Kubernetes.", "Why run one FastAPI process per container in Kubernetes?", "Run a single server process per container when scaling replicas with Kubernetes."),
    ("eng_mlx_lm_lora", "Memory Optimization", "Enable grad_checkpoint: true in the YAML config to trade compute for lower unified memory usage.", "Which MLX config flag reduces training memory?", "Enable grad_checkpoint: true in the YAML config to lower unified memory usage."),
    ("eng_mlx_lm_lora", "Prompt Masking", "Set mask_prompt: true so loss is computed exclusively on assistant completions.", "What does mask_prompt: true do during QLoRA training?", "It computes training loss exclusively on assistant completions."),
    ("eng_mlx_lm_readme", "Serving", "Use mlx_lm.server --adapter-path adapters/v1 --port 8080 to serve an adapter locally.", "How do you serve an MLX LoRA adapter locally?", "Run mlx_lm.server --adapter-path adapters/v1 --port 8080."),
    ("pub_fastapi_overview", "Foundations", "FastAPI is built on Starlette for web routing and Pydantic for data validation.", "Which two libraries power FastAPI?", "FastAPI is built on Starlette for web routing and Pydantic for data validation."),
    ("pub_fastapi_overview", "Docs", "FastAPI automatically generates interactive OpenAPI and JSON Schema documentation.", "How does FastAPI provide interactive API docs?", "It automatically generates interactive OpenAPI and JSON Schema documentation."),
]

UNANSWERABLE_QUESTIONS = [
    "What is the company paid parental leave policy?",
    "What is the recipe for chocolate chip cookies?",
    "What is the corporate travel per diem for Europe?",
    "How do I configure Oracle RAC failover on Windows?",
    "What is the current weather forecast in Tokyo?",
    "Who won the 2026 championship final?",
    "How do I replace brake pads on a Honda Civic?",
    "What is the exact stock price of Apple today?",
]


def build_examples(total: int = 600, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    examples: list[dict] = []

    for i in range(total):
        is_abstention = (i % 6 == 0)  # ~16.7% abstention examples
        doc_id, section, fact, question, answer = rng.choice(GROUNDED_TEMPLATES)
        chunk_idx = rng.randint(0, 14)
        chunk_id = f"{doc_id}:c{chunk_idx}"

        if is_abstention:
            unans_q = rng.choice(UNANSWERABLE_QUESTIONS)
            payload = {
                "answer": "Insufficient evidence in provided context.",
                "citations": [],
                "confidence": "low",
            }
            user_text = f"Context: [{chunk_id}] (Section: {section}) {fact}\nQuestion: {unans_q}"
        else:
            payload = {
                "answer": answer,
                "citations": [chunk_id],
                "confidence": "high",
            }
            user_text = f"Context: [{chunk_id}] (Section: {section}) {fact}\nQuestion: {question}"

        examples.append(
            {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": json.dumps(payload)},
                ]
            }
        )

    rng.shuffle(examples)
    return examples


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def main() -> None:
    rows = build_examples(total=600, seed=42)
    n_train = int(len(rows) * 0.8)
    n_valid = int(len(rows) * 0.1)

    train_rows = rows[:n_train]
    valid_rows = rows[n_train : n_train + n_valid]
    test_rows = rows[n_train + n_valid :]

    write_jsonl(DATA_DIR / "train.jsonl", train_rows)
    write_jsonl(DATA_DIR / "valid.jsonl", valid_rows)
    write_jsonl(DATA_DIR / "test.jsonl", test_rows)

    print(
        f"Generated splits -> train={len(train_rows)}, "
        f"valid={len(valid_rows)}, test={len(test_rows)}"
    )


if __name__ == "__main__":
    main()
