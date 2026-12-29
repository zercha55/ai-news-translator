"""End-to-end tests for slideshow extraction, translation, batch rendering, and Instagram helpers."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image

from ai_news_translator.extractor import (
    ExtractionError,
    extract_images_from_zip_bytes,
    extract_slides_from_pptx_bytes,
    extract_slides_from_text,
    extract_slides_from_uploads,
    load_slide_images_from_folder,
    sort_slide_files,
)
from ai_news_translator.formatter import reformat_pptx_bytes, render_slide_png
from ai_news_translator.instagram import (
    InstagramFetchError,
    fetch_carousel_from_graph_api,
    parse_instagram_shortcode,
)
from ai_news_translator.models import PlatformPreset, SlideContent, ThemePreset, TranslationParams
from ai_news_translator.pipeline import (
    run_batch_slide_pipeline,
    run_slide_pipeline,
    run_upload_pipeline,
)
from ai_news_translator.translator import DemoTranslator


def _build_minimal_pptx(slide_paragraphs: list[list[str]]) -> bytes:
    """Create a valid minimal .pptx archive in memory for testing."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types/>')
        for idx, paragraphs in enumerate(slide_paragraphs, start=1):
            p_xml = "".join(
                f"<a:p><a:r><a:t>{text}</a:t></a:r></a:p>" for text in paragraphs
            )
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                f"<p:cSld><p:spTree><p:sp><p:txBody>{p_xml}</p:txBody></p:sp></p:spTree></p:cSld>"
                "</p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", slide_xml)
    return buf.getvalue()


class TestSlideshowPipeline(unittest.TestCase):
    def test_natural_sort_for_numbered_instagram_pngs(self) -> None:
        files = [(f"{n}.png", b"img") for n in [10, 2, 1, 11, 3]]
        ordered = [name for name, _ in sort_slide_files(files)]
        self.assertEqual(ordered, ["1.png", "2.png", "3.png", "10.png", "11.png"])

    def test_load_slide_images_from_folder_in_numeric_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            for name in ["10.png", "2.png", "1.png", "3.jpg", ".DS_Store", "notes.txt"]:
                (folder / name).write_bytes(b"data")
            loaded = load_slide_images_from_folder(folder)
            self.assertEqual([name for name, _ in loaded], ["1.png", "2.png", "3.jpg", "10.png"])

    def test_extract_images_from_zip_ignores_macosx_and_sorts_naturally(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("carousel/10.png", b"img10")
            zf.writestr("carousel/2.png", b"img2")
            zf.writestr("carousel/1.png", b"img1")
            zf.writestr("__MACOSX/carousel/._1.png", b"junk")
            zf.writestr("carousel/.hidden.png", b"junk")

        extracted = extract_images_from_zip_bytes(buf.getvalue())
        self.assertEqual([name for name, _ in extracted], ["1.png", "2.png", "10.png"])

    def test_extract_pptx_preserves_numeric_slide_order(self) -> None:
        raw_slides = [[f"Headline {i}", f"Point A for slide {i}"] for i in range(1, 12)]
        pptx_bytes = _build_minimal_pptx(raw_slides)

        extracted = extract_slides_from_pptx_bytes(pptx_bytes)
        self.assertEqual(len(extracted), 11)
        self.assertEqual([s.headline for s in extracted], [f"Headline {i}" for i in range(1, 12)])
        self.assertEqual(extracted[1].body_lines, ["Point A for slide 2"])

    def test_extract_markdown_slides(self) -> None:
        md = "# Breaking AI News\n- Faster reasoning\n- Lower cost\n---\n# Why It Matters\n- Available today\n"
        slides = extract_slides_from_text(md)
        self.assertEqual(len(slides), 2)
        self.assertEqual(slides[0].headline, "Breaking AI News")
        self.assertEqual(slides[0].body_lines, ["Faster reasoning", "Lower cost"])
        self.assertEqual(slides[1].headline, "Why It Matters")

    def test_demo_translator_preserves_brand_terms(self) -> None:
        slides = [
            SlideContent(
                index=1,
                headline="Breaking AI News",
                body_lines=["OpenAI launches new LLM with faster reasoning"],
            )
        ]
        params = TranslationParams(
            target_language="Spanish",
            source_language="English",
            preserve_terms=["OpenAI", "LLM"],
            translator_provider="demo",
        )
        translated = DemoTranslator().translate_slides(slides, params)
        self.assertEqual(translated[0].headline, "Últimas noticias de IA")
        self.assertIn("OpenAI", translated[0].body_lines[0])
        self.assertIn("LLM", translated[0].body_lines[0])

    def test_render_slide_png_dimensions_and_cjk_support(self) -> None:
        slide = SlideContent(
            index=1,
            headline="AI最新ニュース速報",
            body_lines=["より高速な推論", "低コスト化", "本日より提供開始"],
        )
        params = TranslationParams(
            target_language="Japanese",
            platform=PlatformPreset.INSTAGRAM_PORTRAIT,
            theme=ThemePreset.BOLD_SIGNAL,
            brand_handle="@ainews_jp",
        )
        png_bytes = render_slide_png(slide, total_slides=3, params=params)
        with Image.open(io.BytesIO(png_bytes)) as img:
            self.assertEqual(img.size, (1080, 1350))
            self.assertEqual(img.format, "PNG")

    def test_pptx_roundtrip_reformatting(self) -> None:
        pptx_bytes = _build_minimal_pptx(
            [
                ["Breaking AI News", "Faster reasoning", "Lower cost"],
                ["Why It Matters", "Available today"],
            ]
        )
        slides = extract_slides_from_pptx_bytes(pptx_bytes)
        params = TranslationParams(target_language="French", translator_provider="demo")
        translated = DemoTranslator().translate_slides(slides, params)

        reformatted_pptx = reformat_pptx_bytes(pptx_bytes, translated)
        re_extracted = extract_slides_from_pptx_bytes(reformatted_pptx)
        self.assertEqual(re_extracted[0].headline, "Dernières actus IA")
        self.assertEqual(re_extracted[1].headline, "Pourquoi c'est important")

    def test_full_upload_pipeline_produces_pngs_zip_and_pptx(self) -> None:
        pptx_bytes = _build_minimal_pptx(
            [
                ["Breaking AI News", "OpenAI releases faster reasoning model"],
                ["Key Takeaways", "Lower cost", "Available today"],
            ]
        )
        params = TranslationParams(
            target_language="Spanish",
            source_language="auto",
            platform=PlatformPreset.SQUARE,
            theme=ThemePreset.LIGHT_CLEAN,
            preserve_terms=["OpenAI"],
            output_format="both",
            translator_provider="demo",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_upload_pipeline(
                [("ai_news.pptx", pptx_bytes)],
                params,
                jobs_dir=Path(tmpdir),
            )
            self.assertEqual(result.slide_count, 2)
            self.assertEqual(result.dimensions, (1080, 1080))
            self.assertEqual(result.translator_used, "demo")
            self.assertIsNotNone(result.pptx_download_url)

            job_dir = Path(tmpdir) / result.job_id
            self.assertTrue((job_dir / "slide_01.png").is_file())
            self.assertTrue((job_dir / "slide_02.png").is_file())
            self.assertTrue((job_dir / "slides.zip").is_file())
            self.assertTrue((job_dir / "translated.pptx").is_file())

            with zipfile.ZipFile(job_dir / "slides.zip", "r") as zf:
                self.assertEqual(sorted(zf.namelist()), ["slide_01.png", "slide_02.png"])

    def test_batch_pipeline_generates_per_language_folders(self) -> None:
        slides = [
            SlideContent(index=1, headline="Breaking AI News", body_lines=["Faster reasoning"]),
            SlideContent(index=2, headline="Why It Matters", body_lines=["Available today"]),
        ]
        base_params = TranslationParams(
            target_language="Spanish",
            source_language="English",
            translator_provider="demo",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            batch = run_batch_slide_pipeline(
                slides=slides,
                target_languages=["Spanish", "French", "Japanese"],
                base_params=base_params,
                jobs_dir=Path(tmpdir),
            )
            self.assertEqual(batch.slide_count, 2)
            self.assertEqual(len(batch.results), 3)
            batch_zip = Path(tmpdir) / batch.batch_id / "batch.zip"
            self.assertTrue(batch_zip.is_file())
            with zipfile.ZipFile(batch_zip, "r") as zf:
                self.assertEqual(
                    sorted(zf.namelist()),
                    [
                        "es/slide_01.png",
                        "es/slide_02.png",
                        "fr/slide_01.png",
                        "fr/slide_02.png",
                        "ja/slide_01.png",
                        "ja/slide_02.png",
                    ],
                )

    def test_slide_pipeline_story_format(self) -> None:
        slides = [
            SlideContent(
                index=1,
                headline="What Changed",
                body_lines=["A very long translated bullet point " * 8],
            )
        ]
        params = TranslationParams(
            target_language="German",
            platform=PlatformPreset.STORY,
            translator_provider="demo",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_slide_pipeline(slides, params, jobs_dir=Path(tmpdir))
            with Image.open(Path(tmpdir) / result.job_id / "slide_01.png") as img:
                self.assertEqual(img.size, (1080, 1920))

    def test_instagram_helpers(self) -> None:
        self.assertEqual(
            parse_instagram_shortcode("https://www.instagram.com/p/C9AbCdEf123/"),
            "C9AbCdEf123",
        )
        with mock.patch.dict(os.environ, {"INSTAGRAM_ACCESS_TOKEN": ""}, clear=False):
            with self.assertRaises(InstagramFetchError):
                fetch_carousel_from_graph_api("17890000000000")

    def test_in_place_renderer_adapts_to_dark_and_light_slides(self) -> None:
        from ai_news_translator.formatter import render_in_place_slide_png
        from ai_news_translator.models import TextRegion

        for bg_rgb, fg_rgb in [((10, 10, 15), (255, 255, 255)), ((245, 245, 245), (20, 20, 25))]:
            base = Image.new("RGB", (600, 800), bg_rgb)
            # Draw a contrasting block to simulate original text pixels inside the region
            for x in range(120, 480, 4):
                for y in range(520, 560, 4):
                    base.putpixel((x, y), fg_rgb)
            buf = io.BytesIO()
            base.save(buf, format="PNG")

            slide = SlideContent(
                index=1,
                headline="HOLA MUNDO",
                regions=[
                    TextRegion(
                        bbox=(100, 500, 500, 580),
                        text="HOLA MUNDO",
                        font_height=42,
                        align="center",
                        is_all_caps=True,
                    )
                ],
            )
            params = TranslationParams(target_language="Spanish", translator_provider="demo")
            out_png = render_in_place_slide_png(buf.getvalue(), slide, params)
            with Image.open(io.BytesIO(out_png)) as result_img:
                self.assertEqual(result_img.size, (600, 800))
                # Top non-text area must remain untouched
                self.assertEqual(result_img.getpixel((50, 50)), bg_rgb)

    def test_visual_font_matcher_distinguishes_weights_and_families(self) -> None:
        from PIL import ImageDraw, ImageFont
        from ai_news_translator.font_matcher import match_region_font

        for font_path, expect_bold in [
            ("/usr/share/fonts/opentype/inter/Inter-Black.otf", True),
            ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", False),
        ]:
            if not Path(font_path).is_file():
                continue
            canvas = Image.new("RGB", (600, 140), (0, 0, 0))
            draw = ImageDraw.Draw(canvas)
            font = ImageFont.truetype(font_path, 64)
            word = "GEMINI"
            draw.text((40, 30), word, font=font, fill=(255, 255, 255))
            bbox = canvas.getbbox()
            self.assertIsNotNone(bbox)
            match = match_region_font(canvas, [(bbox, word)], (0, 0, 0), (255, 255, 255))
            self.assertGreater(match.score, 0.55)
            self.assertEqual(match.is_bold, expect_bold)

    def test_unsupported_upload_raises_extraction_error(self) -> None:
        with self.assertRaises(ExtractionError):
            extract_slides_from_uploads([("notes.docx", b"not-supported")])


if __name__ == "__main__":
    unittest.main()
