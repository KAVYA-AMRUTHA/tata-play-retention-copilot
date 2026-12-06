
"""Additional reliability tests for the LLM client."""

import os
import unittest

from unittest.mock import patch, Mock

import mock_llm

from src.llm_client import call_llm


MESSAGES = [
    {
        "role": "user",
        "content": "What is my name?",
    }
]


def make_response(status_code, content="Test response"):
    """Construct a simulated HTTP response."""

    response = Mock()

    response.status_code = status_code
    response.text = f"Simulated HTTP {status_code}"

    response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": content
                },
                "finish_reason": "stop",
            }
        ]
    }

    return response


class TestLLMClient(unittest.TestCase):
    """Verify retry behaviour and client configuration."""

    def setUp(self):
        """Reset the mock and enforce offline mode."""

        mock_llm.reset()

        environment = patch.dict(
            os.environ,
            {"LLM_MODE": "mock"},
        )

        environment.start()
        self.addCleanup(environment.stop)

    def test_non_retryable_errors(self):
        """Verify that HTTP 400, 401 and 404 never retry."""

        for status in [400, 401, 404]:

            with self.subTest(status=status):

                with patch(
                    "mock_llm.post",
                    return_value=make_response(status),
                ) as post:

                    with patch(
                        "src.llm_client.time.sleep"
                    ) as sleep:

                        with self.assertRaisesRegex(
                            RuntimeError,
                            f"HTTP {status}",
                        ):
                            call_llm(MESSAGES)

                        self.assertEqual(post.call_count, 1)
                        sleep.assert_not_called()

                print(
                    f"HTTP {status}: "
                    "one POST call, zero retries - PASS"
                )

    def test_three_retries_then_success(self):
        """Verify recovery on the final permitted retry."""

        responses = [
            make_response(429),
            make_response(429),
            make_response(429),
            make_response(200, "Recovered successfully"),
        ]

        with patch(
            "mock_llm.post",
            side_effect=responses,
        ) as post:

            with patch(
                "src.llm_client.time.sleep"
            ) as sleep:

                result = call_llm(MESSAGES)

                self.assertEqual(
                    result,
                    "Recovered successfully",
                )

                self.assertEqual(post.call_count, 4)

                delays = [
                    item.args[0]
                    for item in sleep.call_args_list
                ]

                self.assertEqual(
                    delays,
                    [0.05, 0.10, 0.20],
                )

        print("Recovery after three retries: PASS")
        print("Total POST calls:", post.call_count)
        print("Backoff delays:", delays)

    def test_retry_exhaustion(self):
        """Verify that persistent rate limiting raises an error."""

        with patch(
            "mock_llm.post",
            return_value=make_response(429),
        ) as post:

            with patch(
                "src.llm_client.time.sleep"
            ) as sleep:

                with self.assertRaisesRegex(
                    RuntimeError,
                    "after 3 retries",
                ):
                    call_llm(MESSAGES)

                self.assertEqual(post.call_count, 4)
                self.assertEqual(sleep.call_count, 3)

        print("Retry exhaustion: PASS")
        print("Maximum POST calls:", post.call_count)
        print("Maximum retries:", sleep.call_count)

    def test_live_mode_missing_key(self):
        """Verify live mode rejects a missing API key."""

        with patch.dict(
            os.environ,
            {
                "LLM_MODE": "live",
                "OPENROUTER_API_KEY": "",
            },
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "OPENROUTER_API_KEY",
            ):
                call_llm(MESSAGES)

        print("Missing live API key handling: PASS")

    def test_live_mode_configuration(self):
        """Verify live request configuration without network access."""

        with patch.dict(
            os.environ,
            {
                "LLM_MODE": "live",
                "OPENROUTER_API_KEY": "test-placeholder",
            },
        ):

            with patch(
                "requests.post",
                return_value=make_response(
                    200,
                    "Simulated live response",
                ),
            ) as live_post:

                with patch("mock_llm.post") as offline_post:

                    result = call_llm(MESSAGES)

                    self.assertEqual(
                        result,
                        "Simulated live response",
                    )

                    live_post.assert_called_once()
                    offline_post.assert_not_called()

                    args, kwargs = live_post.call_args

                    self.assertEqual(
                        args[0],
                        mock_llm.URL,
                    )

                    self.assertEqual(
                        kwargs["headers"]["Authorization"],
                        "Bearer test-placeholder",
                    )

                    self.assertEqual(
                        kwargs["headers"]["Content-Type"],
                        "application/json",
                    )

                    self.assertEqual(
                        kwargs["json"]["model"],
                        "openai/gpt-4o-mini",
                    )

                    self.assertEqual(
                        kwargs["json"]["messages"],
                        MESSAGES,
                    )

                    self.assertEqual(
                        kwargs["json"]["temperature"],
                        0.0,
                    )

                    self.assertEqual(
                        kwargs["json"]["max_tokens"],
                        300,
                    )

        print("Live mode configuration: PASS")
        print("Real network requests: 0")


if __name__ == "__main__":
    unittest.main(verbosity=2)

