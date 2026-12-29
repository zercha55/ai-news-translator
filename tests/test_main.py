"""Basic tests for the Hello World entrypoint."""

import unittest

from ai_news_translator.main import get_greeting


class TestMain(unittest.TestCase):
    def test_get_greeting(self) -> None:
        self.assertEqual(
            get_greeting(),
            "Hello, world! AI News Translator bot is ready.",
        )


if __name__ == "__main__":
    unittest.main()
