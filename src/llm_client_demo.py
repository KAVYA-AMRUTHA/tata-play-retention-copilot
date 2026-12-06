
"""Demonstrate and verify the required offline LLM API behaviours."""

import os
import logging
from unittest.mock import patch

import mock_llm

from src.llm_client import call_llm, MODEL


HEADERS = {
    "Authorization": "Bearer offline-placeholder",
    "Content-Type": "application/json",
}

SIMPLE_MESSAGES = [
    {
        "role": "user",
        "content": "What is my name?",
    }
]


def build_payload(messages, max_tokens=300):
    """Build a chat-completion request payload."""

    return {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }


def demonstrate_http_errors():
    """Verify missing authorization and incorrect URL errors."""

    print("\nDEMONSTRATION A: HTTP ERRORS")
    print("-" * 60)

    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers={
            "Content-Type": "application/json"
        },
        json=build_payload(SIMPLE_MESSAGES),
    )

    print("Missing Authorization:", response.status_code)

    assert response.status_code == 401

    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL + "/invalid",
        headers=HEADERS,
        json=build_payload(SIMPLE_MESSAGES),
    )

    print("Incorrect URL:", response.status_code)

    assert response.status_code == 404

    print("Demonstration A: PASS")


def demonstrate_truncation():
    """Verify token-limit truncation and client warning."""

    print("\nDEMONSTRATION B: TOKEN TRUNCATION")
    print("-" * 60)

    mock_llm.reset()

    response = mock_llm.post(
        mock_llm.URL,
        headers=HEADERS,
        json=build_payload(
            SIMPLE_MESSAGES,
            max_tokens=3,
        ),
    )

    assert response.status_code == 200

    choice = response.json()["choices"][0]

    print("HTTP status:", response.status_code)
    print("Maximum tokens:", 3)
    print("Returned text:", choice["message"]["content"])
    print("Finish reason:", choice["finish_reason"])

    assert choice["finish_reason"] == "length"

    mock_llm.reset()

    text = call_llm(
        SIMPLE_MESSAGES,
        max_tokens=3,
    )

    print("Client returned text:", text)

    print("Demonstration B: PASS")


def demonstrate_conversation_memory():
    """Verify that conversation history must be supplied."""

    print("\nDEMONSTRATION C: CONVERSATION MEMORY")
    print("-" * 60)

    mock_llm.reset()

    without_history = call_llm(
        [
            {
                "role": "user",
                "content": "What is my name?",
            }
        ]
    )

    print("Without conversation history:")
    print(without_history)

    assert without_history == "I do not know your name."

    mock_llm.reset()

    messages = [
        {
            "role": "user",
            "content": "My name is Asha.",
        },
        {
            "role": "assistant",
            "content": "Nice to meet you, Asha.",
        },
        {
            "role": "user",
            "content": "What is my name?",
        },
    ]

    with_history = call_llm(messages)

    print("\nWith conversation history:")
    print(with_history)

    assert with_history == "Your name is Asha."

    print("Demonstration C: PASS")


def demonstrate_rate_limit_recovery():
    """Verify recovery from exactly three rate-limit responses."""

    print("\nDEMONSTRATION D: RATE-LIMIT RECOVERY")
    print("-" * 60)

    mock_llm.reset()

    original_post = mock_llm.post

    statistics = {
        "post_calls": 0,
        "rate_limited": 0,
        "successful_responses": 0,
    }

    def tracked_post(*args, **kwargs):
        """Count actual API calls and response statuses."""

        statistics["post_calls"] += 1

        response = original_post(*args, **kwargs)

        if response.status_code == 429:
            statistics["rate_limited"] += 1

        if response.status_code == 200:
            statistics["successful_responses"] += 1

        return response

    completed_requests = 0

    with patch.object(
        mock_llm,
        "post",
        side_effect=tracked_post,
    ):

        for request_number in range(1, 31):

            text = call_llm(SIMPLE_MESSAGES)

            assert isinstance(text, str)

            completed_requests += 1

            print(
                f"Request {request_number:02d}: SUCCESS"
            )

    print("\nRATE-LIMIT SUMMARY")
    print("Requested calls:", 30)
    print("Completed requests:", completed_requests)
    print("Rate-limited responses:", statistics["rate_limited"])
    print("Successful responses:", statistics["successful_responses"])
    print("Total calls to post:", statistics["post_calls"])

    assert completed_requests == 30
    assert statistics["rate_limited"] == 3
    assert statistics["successful_responses"] == 30
    assert statistics["post_calls"] == 33

    print("Demonstration D: PASS")


def main():
    """Execute all required demonstrations in offline mode."""

    logging.basicConfig(
        level=logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    print("=" * 60)
    print("RELIABLE LLM CLIENT - PART D1")
    print("=" * 60)

    with patch.dict(os.environ, {"LLM_MODE": "mock"}):

        demonstrate_http_errors()
        demonstrate_truncation()
        demonstrate_conversation_memory()
        demonstrate_rate_limit_recovery()

    print("\n" + "=" * 60)
    print("ALL FOUR MANDATORY DEMONSTRATIONS PASSED")
    print("PART D1 ACCEPTANCE: PASS")
    print("=" * 60)


if __name__ == "__main__":
    main()
