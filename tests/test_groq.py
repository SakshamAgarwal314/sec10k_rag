"""Test the Groq client with fake HTTP responses."""

import pytest
import requests

from sec_rag.generation import groq_llm


def reply(status, content="Fine [1].", finish="stop", **headers):
    response = requests.Response()
    response.status_code = status
    response.headers.update(headers)
    response.json = lambda: {
        "choices": [{"message": {"content": content}, "finish_reason": finish}]
    }
    return response


@pytest.fixture
def send(monkeypatch):
    waits = []
    monkeypatch.setattr(groq_llm, "_api_key", lambda: "secret-key")
    monkeypatch.setattr(groq_llm.time, "sleep", waits.append)

    def run(*responses):
        queue = list(responses)
        monkeypatch.setattr(groq_llm.requests, "post", lambda *_, **__: queue.pop(0))
        return groq_llm.generate_with_groq([], 100)

    run.waits = waits
    return run


def test_short_rate_limit_is_retried(send):
    assert send(reply(429, **{"retry-after": "2"}), reply(200)) == "Fine [1]."
    assert send.waits == [2.0]


def test_long_rate_limit_fails_without_waiting(send):
    with pytest.raises(groq_llm.GroqError, match="429"):
        send(reply(429, **{"retry-after": "3600"}))
    assert send.waits == []


@pytest.mark.parametrize(
    "response", [reply(500), reply(200, content=""), reply(200, finish="length")]
)
def test_unusable_responses_raise_without_the_key(send, response):
    with pytest.raises(groq_llm.GroqError) as error:
        send(response)
    assert "secret-key" not in str(error.value)
