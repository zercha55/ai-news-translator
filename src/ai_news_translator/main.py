"""Entry point for the AI News Translator backend bot."""

from ai_news_translator.server import get_greeting, run_server

__all__ = ["get_greeting", "main"]


def main() -> None:
    """Run the backend HTTP server."""
    run_server()


if __name__ == "__main__":
    main()
