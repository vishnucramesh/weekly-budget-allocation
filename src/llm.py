"""LLM layer — LangChain ChatOpenAI against any OpenAI-compatible endpoint.

Three structured calls, one per graph step. Each binds its pydantic schema via
`with_structured_output(method="json_schema")` — this sends
`response_format: json_schema`, which vLLM enforces with guided decoding (works
on a bare server; no --tool-call-parser needed). Each returns `None` on any
failure so the graph degrades to the deterministic baseline rather than crashing.
"""
from __future__ import annotations

import os
from typing import Optional

from . import config
from .prompts import (ANALYZE_SYSTEM_PROMPT, RESOLUTION_SYSTEM_PROMPT,
                      SYSTEM_PROMPT, build_resolution_prompt, build_user_prompt)
from .schema import BriefAnalysis, LLMDraft, ResolutionSet


def make_llm():
    from langchain_openai import ChatOpenAI

    s = config.settings
    return ChatOpenAI(
        base_url=s.llm_base_url,
        api_key=s.llm_api_key,
        model=s.llm_model,
        temperature=s.llm_temperature,
        timeout=s.llm_timeout,
        max_retries=1,
    )


def _structured(schema, system: str, user: str):
    llm = make_llm().with_structured_output(schema, method="json_schema")
    return llm.invoke([("system", system), ("human", user)])


def analyze(campaigns: list[dict], brief: str, total_budget: int) -> Optional[BriefAnalysis]:
    """Call #1: parse constraints + find distinct contradictions (no numbers)."""
    try:
        return _structured(BriefAnalysis, ANALYZE_SYSTEM_PROMPT,
                           build_user_prompt(campaigns, brief, total_budget))
    except Exception:  # noqa: BLE001 — degrade, never crash
        return None


def resolve_one(campaigns: list[dict], description: str, affected_ids: list[str],
                total_budget: int) -> Optional[ResolutionSet]:
    """Fan-out worker: question + options for ONE contradiction."""
    try:
        return _structured(ResolutionSet, RESOLUTION_SYSTEM_PROMPT,
                           build_resolution_prompt(campaigns, description, affected_ids, total_budget))
    except Exception:  # noqa: BLE001
        return None


def draft_allocation(campaigns: list[dict], brief: str, total_budget: int,
                     resolutions: Optional[list[str]] = None) -> Optional[LLMDraft]:
    """Call #last: relative spend preferences, resolutions binding."""
    try:
        return _structured(LLMDraft, SYSTEM_PROMPT,
                           build_user_prompt(campaigns, brief, total_budget, resolutions or None))
    except Exception:  # noqa: BLE001
        return None


def setup_observability() -> Optional[str]:
    """Instrument the OpenAI client (which langchain-openai calls underneath)
    with Logfire; returns where traces go (or None). Destinations come from
    `Settings`: Logfire cloud (`logfire_token`) and/or any OTLP backend
    (`otel_exporter_otlp_endpoint`, e.g. the Jaeger container from `make otel-up`)."""
    import logfire

    s = config.settings
    if not (s.logfire_token or s.otel_exporter_otlp_endpoint):
        return None
    if s.otel_exporter_otlp_endpoint:
        os.environ.setdefault("OTEL_EXPORTER_OTLP_ENDPOINT", s.otel_exporter_otlp_endpoint)
    logfire.configure(
        service_name="budget-allocator",
        token=s.logfire_token,
        send_to_logfire="if-token-present",
        console=False,
        metrics=False if not s.logfire_token else None,
    )
    logfire.instrument_openai()  # langchain-openai delegates to the openai SDK
    if s.logfire_token and s.otel_exporter_otlp_endpoint:
        return f"Logfire cloud + OTLP {s.otel_exporter_otlp_endpoint}"
    if s.logfire_token:
        return "Logfire cloud"
    return f"OTLP backend at {s.otel_exporter_otlp_endpoint} (Jaeger UI: http://localhost:16686)"
