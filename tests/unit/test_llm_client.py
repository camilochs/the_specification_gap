"""Tests for src/llm/client.py using the MockLLMClient."""

import pytest

from tests.conftest import MockLLMClient


@pytest.mark.asyncio
async def test_mock_client_text_response(mock_llm_client: MockLLMClient):
    result = await mock_llm_client.complete(
        messages=[{"role": "user", "content": "hello"}],
        agent_name="test",
    )
    assert result == "mock response"
    assert len(mock_llm_client.call_history) == 1
    assert mock_llm_client.call_history[0].agent == "test"


@pytest.mark.asyncio
async def test_mock_client_canned_responses():
    client = MockLLMClient(responses=["first", "second", "third"])
    r1 = await client.complete(messages=[{"role": "user", "content": "1"}])
    r2 = await client.complete(messages=[{"role": "user", "content": "2"}])
    r3 = await client.complete(messages=[{"role": "user", "content": "3"}])
    assert r1 == "first"
    assert r2 == "second"
    assert r3 == "third"
    assert client._call_count == 3


@pytest.mark.asyncio
async def test_mock_client_tracks_history():
    client = MockLLMClient(responses=["a", "b"])
    await client.complete(messages=[{"role": "user", "content": "x"}], agent_name="agent_a")
    await client.complete(
        messages=[{"role": "user", "content": "y"}],
        agent_name="agent_b",
        system="sys prompt",
    )
    assert len(client.call_history) == 2
    assert client.call_history[0].agent == "agent_a"
    assert client.call_history[1].agent == "agent_b"
    assert client.call_history[1].system == "sys prompt"


@pytest.mark.asyncio
async def test_mock_client_total_cost():
    client = MockLLMClient(responses=["a"])
    await client.complete(messages=[{"role": "user", "content": "x"}])
    # MockLLMClient sets cost_usd=0.0
    assert client.total_cost == 0.0


@pytest.mark.asyncio
async def test_mock_client_total_tokens():
    client = MockLLMClient(responses=["a", "b"])
    await client.complete(messages=[{"role": "user", "content": "x"}])
    await client.complete(messages=[{"role": "user", "content": "y"}])
    # MockLLMClient uses 100 input, 50 output per call
    inp, out = client.total_tokens
    assert inp == 200
    assert out == 100
