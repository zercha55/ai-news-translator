"""CLI and server entrypoint for AI News Translator."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ai_news_translator.instagram import fetch_slides_from_link
from ai_news_translator.ocr import load_images_from_folder
from ai_news_translator.pipeline import DEFAULT_JOBS_DIR, translate_images
from ai_news_translator.server import run_server
from ai_news_translator.verifier import verify_line


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-news-translator",
        description="100% free in-place slideshow translator for images and Instagram links.",
    )
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="Run the FastAPI server (default).")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)

    tr = sub.add_parser("translate", help="Translate slide PNGs, a folder, a .zip, or an Instagram URL.")
    tr.add_argument("inputs", nargs="+", help="Image file(s), folder of PNGs, .zip, or Instagram post URL.")
    tr.add_argument("--to", required=True, dest="target_languages", help="Target language(s), comma-separated.")
    tr.add_argument("--from", default="auto", dest="source_language", help="Source language or 'auto'.")
    tr.add_argument("--handle", default=None, help="Optional page handle replacing small source badge.")
    tr.add_argument("--preserve", default="", help="Extra comma-separated terms to keep untranslated.")
    tr.add_argument("--verify", action="store_true", help="Cross-check translations against a second engine.")
    tr.add_argument("--checker", default="auto", choices=["auto", "argos", "mint"], help="Secondary verification engine.")
    tr.add_argument("--output-dir", default=str(DEFAULT_JOBS_DIR))

    vf = sub.add_parser("verify", help="Cross-check a translation against Argos or Wikimedia MinT.")
    vf.add_argument("original", help="Original source text.")
    vf.add_argument("translated", help="Translated text to verify.")
    vf.add_argument("--to", required=True, dest="target_language", help="Target language.")
    vf.add_argument("--from", default="en", dest="source_language", help="Source language.")
    vf.add_argument("--checker", default="auto", choices=["auto", "argos", "mint"])
    vf.add_argument("--threshold", type=float, default=0.55)
    return parser


def _load_inputs(raw_inputs: list[str]) -> list[tuple[str, bytes]]:
    if len(raw_inputs) == 1 and raw_inputs[0].startswith(("http://", "https://")):
        return fetch_slides_from_link(raw_inputs[0])

    files: list[tuple[str, bytes]] = []
    for raw in raw_inputs:
        p = Path(raw)
        if p.is_dir():
            files.extend(load_images_from_folder(p))
        elif p.is_file():
            files.append((p.name, p.read_bytes()))
        else:
            print(f"Error: not found: {raw}", file=sys.stderr)
            sys.exit(1)
    return files


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "verify":
        report = verify_line(
            original_text=args.original,
            translated_text=args.translated,
            target_language=args.target_language,
            source_language=args.source_language,
            checker=args.checker,
            threshold=args.threshold,
        )
        print(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return

    if args.command == "translate":
        files = _load_inputs(args.inputs)
        langs = [s.strip() for s in args.target_languages.split(",") if s.strip()]
        terms = [t.strip() for t in args.preserve.split(",") if t.strip()]
        result = translate_images(
            files=files,
            target_languages=langs,
            source_language=args.source_language,
            brand_handle=args.handle,
            preserve_terms=terms,
            jobs_dir=Path(args.output_dir),
            verify=args.verify,
            checker=args.checker,
        )
        print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return

    run_server(host=getattr(args, "host", None), port=getattr(args, "port", None))


if __name__ == "__main__":
    main()
