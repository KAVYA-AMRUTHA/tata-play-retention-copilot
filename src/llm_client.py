
"""Reliable chat-completion client with offline and optional live modes."""

import os
import time
import logging

import mock_llm


MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05
MAX_RETRIES = 3

logger = logging.getLogger(__name__)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Return chat-completion text with rate-limit retries.

    Uses the supplied offline mock by default.
    Set LLM_MODE=live and OPENROUTER_API_KEY to use
    the real OpenRouter endpoint.

    Retries HTTP 429 responses up to three times.
    Raises an error for other unsuccessful responses.
    Logs a warning when the response is truncated.
    """

    mode = os.getenv("LLM_MODE", "mock").strip().lower()

    if mode == "live":
        import requests

        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()

        if not api_key:
            raise RuntimeError(
                "Live mode requires OPENROUTER_API_KEY."
            )

        post_function = requests.post

    elif mode == "mock":
        api_key = "offline-placeholder"
        post_function = mock_llm.post

    else:
        raise ValueError(
            f"Unsupported LLM_MODE: {mode}. "
            "Use 'mock' or 'live'."
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):

        response = post_function(
            mock_llm.URL,
            headers=headers,
            json=payload,
            timeout=30,
        )

        status = response.status_code

        if status == 200:
            choice = response.json()["choices"][0]

            finish_reason = choice.get("finish_reason")

            if finish_reason == "length":
                logger.warning(
                    "LLM response truncated: finish_reason=length"
                )

            return choice["message"]["content"]

        if status == 429:

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    "HTTP 429: Rate limit exceeded "
                    "after 3 retries."
                )

            delay = BASE_DELAY * (2 ** attempt)

            logger.warning(
                "HTTP 429: Rate limited. "
                "Retry %d/%d after %.2f seconds.",
                attempt + 1,
                MAX_RETRIES,
                delay,
            )

            time.sleep(delay)
            continue

        error_messages = {
            400: "Bad request",
            401: "Unauthorized",
            404: "Endpoint not found",
        }

        error = error_messages.get(
            status, "Unexpected API error"
        )

        raise RuntimeError(
            f"HTTP {status}: {error}. "
            f"Response: {response.text}"
        )

    raise RuntimeError("LLM request failed.")
