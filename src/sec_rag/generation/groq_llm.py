"""Generate answers with a model hosted by Groq."""

from __future__ import annotations

import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[3]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
REQUEST_TIMEOUT_SECONDS = 45
# Leaves room for the model's hidden reasoning on top of the visible answer.
REASONING_TOKEN_ALLOWANCE = 1024
MAX_RATE_LIMIT_WAIT_SECONDS = 15.0


class GroqError(RuntimeError):
    """Raised when Groq cannot return a complete answer."""


def _api_key() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    return os.environ.get("GROQ_API_KEY", "").strip()


def groq_configured() -> bool:
    return bool(_api_key())


def double_check_enabled() -> bool:
    """The second check is optional because it did not raise the graded score."""

    load_dotenv(PROJECT_ROOT / ".env")
    return os.environ.get("GROQ_DOUBLE_CHECK", "").strip().lower() in {"1", "true"}


def _retry_delay(response: requests.Response) -> float | None:
    try:
        delay = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return delay if 0 <= delay <= MAX_RATE_LIMIT_WAIT_SECONDS else None


def generate_with_groq(
    messages: list[dict[str, str]],
    max_new_tokens: int,
    json_reply: bool = False,
    reasoning_effort: str = "low",
) -> str:
    """Return one complete response, waiting once for a short rate limit."""

    payload = {
        "model": DEFAULT_GROQ_MODEL,
        "messages": messages,
        "temperature": 0,
        "reasoning_effort": reasoning_effort,
        "include_reasoning": False,
        "max_completion_tokens": max_new_tokens + REASONING_TOKEN_ALLOWANCE,
    }
    if json_reply:
        payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {_api_key()}"}
    try:
        response = requests.post(
            GROQ_URL, json=payload, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS
        )
        if response.status_code == 429:
            delay = _retry_delay(response)
            if delay is not None:
                time.sleep(delay)
                response = requests.post(
                    GROQ_URL,
                    json=payload,
                    headers=headers,
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
    except requests.RequestException as exc:
        raise GroqError(f"Could not reach Groq: {type(exc).__name__}.") from exc
    if not response.ok:
        raise GroqError(f"Groq returned HTTP {response.status_code}.")

    try:
        choice = response.json()["choices"][0]
        answer = (choice["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise GroqError("Groq returned an unexpected response.") from exc
    if choice.get("finish_reason") == "length":
        raise GroqError("Groq's answer was cut off by the token limit.")
    if not answer:
        raise GroqError("Groq returned an empty answer.")
    return answer
