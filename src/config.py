"""Central configuration via pydantic-settings.

Every tunable value is a field with a default on a single `Settings` model, so
the README's "explicit vs. inferred assumptions" maps 1:1 to this file — and any
of them can be overridden by an environment variable of the same name (read from
the process env or a local .env). Import the `settings` singleton everywhere.
"""
from __future__ import annotations

from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Hard constants from the task (override only for testing) -----------
    total_budget: int = 85_000               # exact weekly budget; total must equal this
    hhi_warning_threshold: float = 0.25      # > 0.25 => concentration warning + alternative
    platform_concentration_cap: float = 0.55  # no platform may exceed 55% of budget

    # --- Brief-derived rule constants (explicit in strategy_brief.txt) ------
    max_cpa_for_scale: float = 50.0          # "do not scale up any campaign if CPA > $50"
    top_n_roas_to_feed: int = 3              # "if a campaign is a top 3 performer by ROAS"

    # --- Inferred thresholds (documented assumptions) -----------------------
    # The brief says high saturation == no room to scale but never gives a number.
    # Data clusters: 0.95/0.88/0.80 are clearly saturated; the rest sit <= 0.60.
    saturation_scale_block: float = 0.80     # >= this => saturated, block scale-up
    high_roas_floor: float = 4.0             # "high ROAS" for the volatility flag heuristic

    # Deterministic allocator weighting (the transparent baseline / fallback):
    # weight = roas * trend_multiplier[trend] * (1 - saturation_penalty_k * saturation)
    # Calibrated so the baseline reproduces all three eval cases within +/-10%.
    trend_multiplier: dict[str, float] = {"rising": 1.2, "flat": 1.0, "declining": 0.6}
    saturation_penalty_k: float = 0.3

    # --- LLM (any OpenAI-compatible endpoint: vLLM, NIM, OpenRouter, ...) ----
    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "dummy-key-vllm-ignores-it"
    llm_model: str = "nvidia/llama-3.3-nemotron-super-49b-v1"
    llm_temperature: float = 0.0
    llm_timeout: float = 120.0

    # --- Observability (both optional, combinable) ---------------------------
    otel_exporter_otlp_endpoint: Optional[str] = None  # e.g. http://localhost:4318 (make otel-up)
    logfire_token: Optional[str] = None


settings = Settings()
