.PHONY: verify test lint serve-base serve-ft

MODEL ?= mlx-community/Qwen3-4B-4bit

verify:
	@uv run python -c "import mlx.core as mx; print('MLX device:', mx.default_device())"

test:
	uv run pytest -v

lint:
	uv run ruff check .

serve-base:
	uv run mlx_lm.server --model $(MODEL) --port 8080

serve-ft:
	uv run mlx_lm.server --model $(MODEL) --adapter-path adapters/v1 --port 8080
