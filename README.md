# mlx-llm-finetune-lab

> **Live Sprint Board:** [AI Architect 3-Day Sprint](https://github.com/users/haunshila/projects/2)

Independent Apple Silicon (MLX) QLoRA/DoRA fine-tuning, dataset versioning, and held-out model evaluation lab (Day 2).
Decoupled from `enterprise-rag-finetune-platform` so models can be evaluated, upgraded, or rolled back without rebuilding the RAG index.

## Sprint Deliverables
- [ ] Versioned `train.jsonl` / `valid.jsonl` / `test.jsonl` dataset + schema validator
- [ ] Held-out baseline benchmark (`eval/baseline_metrics.json`)
- [ ] Reproducible QLoRA/DoRA training run (`configs/qlora_v1.yaml`)
- [ ] Held-out Base vs. Fine-Tuned vs. Hosted quality & cost report (`eval/finetune_report.md`)
