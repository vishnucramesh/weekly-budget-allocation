# Weekly budget allocator — common tasks via uv.
# `make` or `make help` lists targets.

.DEFAULT_GOAL := help
UV := uv run

.PHONY: help install run plan eval graph otel-up otel-down test clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create the venv and install deps (uv sync)
	uv sync

run: ## Run the allocator CLI (human-in-the-loop by default; LLM falls back to baseline)
	$(UV) python -m src.main

plan: ## Run and write the plan to plan.json
	$(UV) python -m src.main --out plan.json

eval: ## Run the eval harness — scores the full system vs. the 3 ground-truth cases
	$(UV) python -m eval.harness

graph: ## Render the LangGraph diagram to docs/graph.mmd + docs/graph.png
	$(UV) python -m src.render_graph

otel-up: ## Start the local trace backend (Jaeger) — UI at http://localhost:16686
	docker compose up -d jaeger

otel-down: ## Stop the local trace backend
	docker compose down

test: ## Run the test suite
	$(UV) pytest -q

clean: ## Remove venv, caches, and generated plans
	rm -rf .venv .pytest_cache plan.json plan_baseline.json
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
