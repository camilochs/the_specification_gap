"""Tests for src/llm/logger.py."""

from src.llm.logger import LLMCallRecord, compute_cost


def test_compute_cost_known_model():
    # claude-sonnet-4-20250514: input=3.0, output=15.0 per 1M tokens
    cost = compute_cost("claude-sonnet-4-20250514", tokens_input=1_000_000, tokens_output=1_000_000)
    assert cost == 3.0 + 15.0


def test_compute_cost_haiku():
    cost = compute_cost("claude-haiku-4-5-20251001", tokens_input=1_000_000, tokens_output=1_000_000)
    assert cost == 0.80 + 4.0


def test_compute_cost_unknown_model_uses_default():
    # Unknown model should use default costs (same as sonnet)
    cost = compute_cost("unknown-model", tokens_input=1_000_000, tokens_output=1_000_000)
    assert cost == 3.0 + 15.0


def test_compute_cost_zero_tokens():
    assert compute_cost("claude-sonnet-4-20250514", 0, 0) == 0.0


def test_compute_cost_small_values():
    cost = compute_cost("claude-sonnet-4-20250514", tokens_input=100, tokens_output=50)
    expected = (100 * 3.0 + 50 * 15.0) / 1_000_000
    assert abs(cost - expected) < 1e-10


def test_llm_call_record_creation():
    record = LLMCallRecord(
        agent="test",
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": "hello"}],
        response="world",
        tokens_input=10,
        tokens_output=5,
        latency_ms=100.0,
        cost_usd=0.001,
    )
    assert record.agent == "test"
    assert record.model == "claude-sonnet-4-20250514"
    assert record.tokens_input == 10
    assert record.timestamp is not None
    assert record.system is None
