"""Entry point for the AI News Translator backend bot."""


def get_greeting() -> str:
    """Return the startup Hello World message."""
    return "Hello, world! AI News Translator bot is ready."


def main() -> None:
    """Run the backend application."""
    print(get_greeting())


if __name__ == "__main__":
    main()
