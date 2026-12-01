"""
LLM Observability & Pipeline Telemetry Subsystem for CogentSearch.
Tracks per-stage latencies, prompt/completion token usage, estimated API costs,
LangGraph retry counts, and failed tool/LLM calls.
"""

from __future__ import annotations
import math
from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field


# Approximate USD per 1M tokens (input, output)
MODEL_PRICING_PER_1M: Dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.05, 0.25),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "deterministic-offline": (0.0, 0.0),
}


class StageTelemetry(BaseModel):
    """Execution telemetry for a single pipeline stage."""

    stage: str
    model: str = "deterministic-offline"
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    status: str = "ok"
    error: Optional[str] = None


class RunObservability(BaseModel):
    """Complete per-query observability payload."""

    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    retry_count: int = 0
    failed_calls: int = 0
    cache_hit: bool = False
    stages: List[StageTelemetry] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars per token / word floor)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Computes estimated API cost in USD from model pricing table."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    cost = (prompt_tokens / 1_000_000.0) * in_price + (completion_tokens / 1_000_000.0) * out_price
    return round(cost, 6)


def extract_token_usage(response: Any, prompt_text: str = "", completion_text: str = "") -> tuple[int, int]:
    """
    Extracts exact token usage from LangChain AIMessage metadata when present,
    falling back to deterministic estimation otherwise.
    """
    usage_meta = getattr(response, "usage_metadata", None)
    if isinstance(usage_meta, dict):
        in_tok = int(usage_meta.get("input_tokens") or 0)
        out_tok = int(usage_meta.get("output_tokens") or 0)
        if in_tok > 0 or out_tok > 0:
            return in_tok, out_tok

    resp_meta = getattr(response, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tok_usage = resp_meta.get("token_usage") or {}
        if isinstance(tok_usage, dict):
            in_tok = int(tok_usage.get("prompt_tokens") or 0)
            out_tok = int(tok_usage.get("completion_tokens") or 0)
            if in_tok > 0 or out_tok > 0:
                return in_tok, out_tok

    return estimate_tokens(prompt_text), estimate_tokens(completion_text)


class ObservabilityAggregator:
    """In-session accumulator for aggregate LLM observability dashboards."""

    def __init__(self) -> None:
        self.runs: List[RunObservability] = []

    def record(self, run: RunObservability | Dict[str, Any]) -> None:
        obs = run if isinstance(run, RunObservability) else RunObservability(**run)
        self.runs.append(obs)

    def summary(self) -> Dict[str, Any]:
        if not self.runs:
            return {
                "total_runs": 0,
                "total_tokens": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_cost_usd": 0.0,
                "avg_latency_ms": 0.0,
                "total_retries": 0,
                "failed_calls": 0,
                "stage_avg_latency_ms": {},
            }

        stage_totals: Dict[str, List[float]] = {}
        for r in self.runs:
            for st in r.stages:
                stage_totals.setdefault(st.stage, []).append(st.latency_ms)

        stage_avgs = {
            k: round(sum(v) / len(v), 2)
            for k, v in stage_totals.items()
        }

        return {
            "total_runs": len(self.runs),
            "total_tokens": sum(r.total_tokens for r in self.runs),
            "prompt_tokens": sum(r.prompt_tokens for r in self.runs),
            "completion_tokens": sum(r.completion_tokens for r in self.runs),
            "total_cost_usd": round(sum(r.estimated_cost_usd for r in self.runs), 6),
            "avg_latency_ms": round(sum(r.total_latency_ms for r in self.runs) / len(self.runs), 2),
            "total_retries": sum(r.retry_count for r in self.runs),
            "failed_calls": sum(r.failed_calls for r in self.runs),
            "stage_avg_latency_ms": stage_avgs,
        }


def build_run_observability(stage_records: List[Dict[str, Any]], retry_count: int = 0) -> RunObservability:
    """Aggregates raw stage dicts stored in AgentState into a RunObservability summary."""
    stages = [StageTelemetry(**s) for s in stage_records]
    total_latency = round(sum(s.latency_ms for s in stages), 2)
    prompt_toks = sum(s.prompt_tokens for s in stages)
    comp_toks = sum(s.completion_tokens for s in stages)
    total_toks = sum(s.total_tokens for s in stages)
    total_cost = round(sum(s.estimated_cost_usd for s in stages), 6)
    failed = sum(1 for s in stages if s.status != "ok")
    errors = [f"{s.stage}: {s.error}" for s in stages if s.error]

    return RunObservability(
        total_latency_ms=total_latency,
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        total_tokens=total_toks,
        estimated_cost_usd=total_cost,
        retry_count=retry_count,
        failed_calls=failed,
        stages=stages,
        errors=errors,
    )
