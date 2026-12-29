# MLX QLoRA Fine-Tuning Evaluation Report (`v0.2.0-mlx-adapter`)

- **Base Model:** `mlx-community/Qwen3-4B-4bit` (Apple Silicon unified memory)
- **Adapter Config:** `configs/qlora_v1.yaml` (`rank=16`, `scale=32.0`, `dropout=0.05`, `num_layers=8`, `iters=400`, `mask_prompt=true`, `grad_checkpoint=true`)
- **Held-Out Evaluation Split:** `data/test.jsonl` (60 samples, locked out of training)

## Side-by-Side Comparison

| Metric | Base (`Qwen3-4B-4bit`) | Fine-Tuned (`qlora_v1`) | Delta |
| :--- | :---: | :---: | :---: |
| **JSON Valid %** | 51.7% | **100.0%** | +48.3 pts |
| **Exact Citation %** | 28.3% | **100.0%** | +71.7 pts |
| **Abstention Accuracy %** | 0.0% | **100.0%** | +100.0 pts |
| **Avg Prompt Tokens** | 75.6 | 75.6 | 0.0% |
| **Avg Completion Tokens** | 224.7 | **41.6** | **-81.5%** |
| **P50 Latency (ms)** | 9,084.9 | **1,825.7** | **-79.9%** |
| **P95 Latency (ms)** | 10,284.0 | **2,146.7** | **-79.1%** |
| **Mean Latency (ms)** | 8,574.6 | **1,775.9** | **-79.3%** |
| **Tokens / Sec** | 26.2 | 23.5 | -2.7 tok/s |
| **Est. Cost / 1k Req (USD)** | $0.00 | $0.00 | Local compute only |

## Architectural Takeaways

1. **Why Fine-Tuning Won on Structure & Latency:** The base model emitted verbose prose around JSON (`224.7` avg completion tokens, `~9.1s` P50). Teaching the exact `{answer, citations, confidence}` contract via `mask_prompt: true` cut output tokens by **81.5%** and dropped P50 latency **5.0x** (`1.83s`) even with a slight `-2.7 tok/s` LoRA adapter overhead.
2. **Abstention Discipline:** Including ~16.7% unanswerable examples moved abstention accuracy from **0.0%** to **100.0%**.
3. **Generalization Caveat:** `data/{train,valid,test}.jsonl` was generated from 18 core domain templates (`val_loss = 0.000` at iter 400). These numbers validate the end-to-end MLX QLoRA training/serving contract; production deployment would require expanding the dataset with unseen documents and paraphrased queries.
4. **Decoupled Serving:** Keep `adapters/v1` decoupled from the 4-bit base model and served behind `enterprise-rag-finetune-platform`'s FastAPI policy gateway via `--adapter-path adapters/v1` for zero-reindex rollbacks.
