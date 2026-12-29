"""Unit tests for the Hello World backend server."""

import unittest

from ai_news_translator.main import get_greeting
from ai_news_translator.server import (
    build_health_payload,
    build_hello_payload,
    render_index_html,
)


class TestMain(unittest.TestCase):
    def test_get_greeting(self) -> None:
        self.assertEqual(
            get_greeting(),
            "Hello, world! AI News Translator bot is ready.",
        )

    def test_health_payload(self) -> None:
        payload = build_health_payload()
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["service"], "ai-news-translator")

    def test_hello_payload(self) -> None:
        payload = build_hello_payload()
        self.assertEqual(payload["message"], get_greeting())
        self.assertIn("timestamp", payload)

    def test_render_index_html(self) -> None:
        html = render_index_html()
        self.assertIn("AI News Translator", html)
        self.assertIn("/api/translate/upload", html)
        self.assertIn("/api/translate/slides", html)


if __name__ == "__main__":
    unittest.main()
