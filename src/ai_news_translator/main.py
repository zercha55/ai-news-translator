"""CLI and server entrypoint for AI News Translator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai_news_translator.extractor import load_slide_images_from_folder
from ai_news_translator.models import PlatformPreset, ThemePreset, TonePreset, TranslationParams
from ai_news_translator.pipeline import (
    DEFAULT_JOBS_DIR,
    run_batch_upload_pipeline,
    run_upload_pipeline,
)
from ai_news_translator.server import get_greeting, run_server

__all__ = ["get_greeting", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-news-translator",
        description="Backend bot to extract, translate, and reformat slideshows for social media.",
    )
    subparsers = parser.add_subparsers(dest="command")

    serve_cmd = subparsers.add_parser("serve", help="Run the FastAPI HTTP backend server (default).")
    serve_cmd.add_argument("--host", default=None, help="Bind host (default: HOST env or 0.0.0.0)")
    serve_cmd.add_argument("--port", type=int, default=None, help="Bind port (default: PORT env or 8000)")

    translate_cmd = subparsers.add_parser(
        "translate",
        help="Translate a folder of numbered PNGs (1.png, 2.png, ...), a .zip, .pptx, .md, or .json slideshow.",
    )
    translate_cmd.add_argument(
        "inputs",
        nargs="+",
        help="Folder of numbered slide PNGs, or file path(s) (.png/.jpg, .zip, .pptx, .md/.txt, .json).",
    )
    translate_cmd.add_argument(
        "--to",
        required=True,
        dest="target_languages",
        help="Target language(s), comma-separated (e.g. 'Spanish' or 'Spanish,French,Japanese').",
    )
    translate_cmd.add_argument("--from", default="auto", dest="source_language", help="Source language or 'auto'.")
    translate_cmd.add_argument(
        "--platform",
        default=PlatformPreset.INSTAGRAM_PORTRAIT.value,
        choices=[p.value for p in PlatformPreset],
        help="Target social-media dimensions.",
    )
    translate_cmd.add_argument(
        "--theme",
        default=ThemePreset.DARK_EDITORIAL.value,
        choices=[t.value for t in ThemePreset],
        help="Visual theme for reformatted slides.",
    )
    translate_cmd.add_argument(
        "--tone",
        default=TonePreset.SOCIAL_NEWS.value,
        choices=[t.value for t in TonePreset],
        help="Translation tone.",
    )
    translate_cmd.add_argument("--handle", default=None, help="Optional brand handle footer (e.g. @ainewsdaily).")
    translate_cmd.add_argument(
        "--preserve",
        default="",
        help="Comma-separated terms to keep untranslated (e.g. 'OpenAI,LLM,Gemini').",
    )
    translate_cmd.add_argument(
        "--output-dir",
        default=str(DEFAULT_JOBS_DIR),
        help="Directory where rendered PNGs and ZIP output will be saved.",
    )
    translate_cmd.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "google_free", "argos", "gemini", "openai", "demo"],
        help="Translation provider.",
    )

    return parser


def _load_cli_inputs(raw_inputs: list[str]) -> list[tuple[str, bytes]]:
    loaded: list[tuple[str, bytes]] = []
    for raw_path in raw_inputs:
        path = Path(raw_path)
        if path.is_dir():
            loaded.extend(load_slide_images_from_folder(path))
        elif path.is_file():
            loaded.append((path.name, path.read_bytes()))
        else:
            print(f"Error: path not found: {path}", file=sys.stderr)
            sys.exit(1)
    return loaded


def main(argv: list[str] | None = None) -> None:
    """Run either the HTTP server (default) or the CLI translation command."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "translate":
        loaded_files = _load_cli_inputs(args.inputs)
        languages = [lang.strip() for lang in args.target_languages.split(",") if lang.strip()]
        if not languages:
            print("Error: --to must include at least one language.", file=sys.stderr)
            sys.exit(1)

        base_params = TranslationParams(
            target_language=languages[0],
            source_language=args.source_language,
            platform=PlatformPreset(args.platform),
            theme=ThemePreset(args.theme),
            tone=TonePreset(args.tone),
            brand_handle=args.handle,
            preserve_terms=args.preserve,
            output_format="both",
            translator_provider=args.provider,
        )
        if len(languages) == 1:
            result = run_upload_pipeline(loaded_files, base_params, jobs_dir=Path(args.output_dir))
        else:
            result = run_batch_upload_pipeline(
                loaded_files,
                languages,
                base_params,
                jobs_dir=Path(args.output_dir),
            )
        print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return

    host = getattr(args, "host", None)
    port = getattr(args, "port", None)
    run_server(host=host, port=port)


if __name__ == "__main__":
    main()
