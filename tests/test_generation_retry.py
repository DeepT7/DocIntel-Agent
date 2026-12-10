"""Unit tests for the shared OpenRouter retry, cooldown, and fallback helper."""

import unittest
from unittest import mock

from app.reasoning import generation


def _response(status_code: int, body: dict | None = None, headers: dict | None = None):
    resp = mock.Mock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.json.return_value = body if body is not None else {}
    resp.raise_for_status.side_effect = (
        RuntimeError(f"HTTP {status_code}") if status_code >= 400 else None
    )
    return resp


class OpenRouterRetryTest(unittest.TestCase):
    def setUp(self):
        generation._MODEL_COOLDOWN.clear()

    def tearDown(self):
        generation._MODEL_COOLDOWN.clear()

    def test_generate_retries_with_retry_after_then_succeeds(self):
        responses = [
            _response(429, headers={"Retry-After": "1"}),
            _response(200, {"choices": [{"message": {"content": "ok"}}], "model": "m1"}),
        ]
        with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), \
             mock.patch("app.reasoning.generation.requests.post", side_effect=responses) as post, \
             mock.patch("app.reasoning.generation.time.sleep") as sleep:
            text = generation._generate_openrouter("hi", models=["m1"], max_retries=2)

        self.assertEqual(text, "ok")
        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(1.0)

    def test_generate_with_tools_falls_back_on_unsupported_status_and_cooldowns(self):
        responses = [
            _response(400),
            _response(503),
            _response(200, {"choices": [{"message": {"content": "done"}}], "model": "m3"}),
        ]
        with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), \
             mock.patch("app.reasoning.generation.requests.post", side_effect=responses), \
             mock.patch("app.reasoning.generation.time.sleep"):
            result = generation._generate_with_tools_openrouter(
                [{"role": "user", "content": "hi"}],
                [{"type": "function", "function": {"name": "t"}}],
                models=["m1", "m2", "m3"],
                max_retries=1,
            )

        self.assertTrue(result["ok"])
        self.assertEqual(result["content"], "done")
        self.assertIn("m2", generation._MODEL_COOLDOWN)
        self.assertNotIn("m1", generation._MODEL_COOLDOWN)

    def test_describe_image_retries_empty_content_and_falls_back(self):
        responses = [
            _response(200, {"choices": [{"message": {"content": ""}}]}),
            _response(200, {"choices": [{"message": {"content": "a chart"}}], "model": "v2"}),
        ]
        with mock.patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}), \
             mock.patch("app.reasoning.generation.requests.post", side_effect=responses), \
             mock.patch("app.reasoning.generation.time.sleep"):
            text = generation._describe_image(
                "data:image/png;base64,abc",
                "describe",
                models=["v1", "v2"],
            )

        self.assertEqual(text, "a chart")


if __name__ == "__main__":
    unittest.main()
