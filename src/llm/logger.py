from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

from pydantic import BaseModel, Field


# Cost per 1M tokens (approximate)
MODEL_COSTS: dict[str, dict[str, float]] = {
    "claude-sonnet-4-20250514": {"input": 3.0, "output": 15.0},
    "claude-haiku-4-5-20251001": {"input": 0.80, "output": 4.0},
}


def compute_cost(model: str, tokens_input: int, tokens_output: int) -> float:
    """Compute estimated USD cost from token counts."""
    costs = MODEL_COSTS.get(model, {"input": 3.0, "output": 15.0})
    return (tokens_input * costs["input"] + tokens_output * costs["output"]) / 1_000_000


class LLMCallRecord(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    agent: str
    model: str
    messages: List[Dict[str, Any]]
    system: Optional[str] = None
    response: Union[str, dict]
    tokens_input: int
    tokens_output: int
    latency_ms: float
    cost_usd: float
