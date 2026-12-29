"""Focused unit and integration tests for AI News Translator."""

from __future__ import annotations

import io
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw, ImageFont

from ai_news_translator.font_matcher import match_region_font
from ai_news_translator.instagram import (
    InstagramFetchError,
    fetch_from_graph_api,
    parse_shortcode,
)
from ai_news_translator.models import SlideRegions, TextRegion, TranslateOptions
from ai_news_translator.ocr import (
    OcrError,
    load_images_from_folder,
    load_images_from_uploads,
    natural_sort_key,
)
from ai_news_translator.pipeline import translate_images
from ai_news_translator.renderer import render_slide_in_place
from ai_news_translator.translator import _protect, _restore


class TestAiNewsTranslator(unittest.TestCase):
    def test_natural_numeric_slide_ordering(self) -> None:
        names = ["10.png", "2.png", "1.png", "11.png", "3.png"]
        self.assertEqual(sorted(names, key=natural_sort_key), ["1.png", "2.png", "3.png", "10.png", "11.png"])

    def test_folder_and_zip_image_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            folder = Path(tmpdir)
            for name in ["10.png", "2.png", "1.png", ".DS_Store", "notes.txt"]:
                (folder / name).write_bytes(b"img")
            loaded = load_images_from_folder(folder)
            self.assertEqual([n for n, _ in loaded], ["1.png", "2.png", "10.png"])

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("slides/10.png", b"a")
            zf.writestr("slides/2.png", b"b")
            zf.writestr("slides/1.png", b"c")
            zf.writestr("__MACOSX/slides/._1.png", b"junk")
        loaded_zip = load_images_from_uploads([("slides.zip", buf.getvalue())])
        self.assertEqual([n for n, _ in loaded_zip], ["1.png", "2.png", "10.png"])

    def test_rejects_non_image_uploads(self) -> None:
        with self.assertRaises(OcrError):
            load_images_from_uploads([("notes.docx", b"invalid")])

    def test_brand_term_protection_roundtrip(self) -> None:
        protected, mapping = _protect("Google Gemini 4 and OpenAI LLM", ["Google", "Gemini", "OpenAI", "LLM"])
        self.assertNotIn("Gemini", protected)
        self.assertEqual(_restore(protected, mapping), "Google Gemini 4 and OpenAI LLM")

    def test_visual_font_matcher_distinguishes_bold_sans_and_serif(self) -> None:
        for path, expect_bold in [
            ("/usr/share/fonts/opentype/inter/Inter-Black.otf", True),
            ("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", False),
        ]:
            if not Path(path).is_file():
                continue
            im = Image.new("RGB", (600, 140), (0, 0, 0))
            ImageDraw.Draw(im).text((40, 30), "GEMINI", font=ImageFont.truetype(path, 64), fill=(255, 255, 255))
            bbox = im.getbbox()
            self.assertIsNotNone(bbox)
            match = match_region_font(im, [(bbox, "GEMINI")], (0, 0, 0), (255, 255, 255))
            self.assertGreater(match.score, 0.55)
            self.assertEqual(match.is_bold, expect_bold)

    def test_in_place_renderer_dark_and_light_slides(self) -> None:
        for bg, fg in [((10, 10, 15), (255, 255, 255)), ((245, 245, 245), (15, 20, 30))]:
            base = Image.new("RGB", (600, 800), bg)
            ImageDraw.Draw(base).rectangle([(120, 520), (480, 560)], fill=fg)
            buf = io.BytesIO()
            base.save(buf, format="PNG")

            slide = SlideRegions(
                index=1,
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
            out_png = render_slide_in_place(buf.getvalue(), slide, TranslateOptions(target_language="Spanish"))
            with Image.open(io.BytesIO(out_png)) as out_im:
                self.assertEqual(out_im.size, (600, 800))
                self.assertEqual(out_im.getpixel((40, 40)), bg)

    def test_batch_pipeline_extracts_once_and_writes_language_folders(self) -> None:
        base = Image.new("RGB", (400, 500), (0, 0, 0))
        buf = io.BytesIO()
        base.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        fake_extracted = [
            SlideRegions(
                index=1,
                regions=[TextRegion(bbox=(40, 300, 360, 380), text="HELLO WORLD", font_height=36, is_all_caps=True)],
            )
        ]

        def _fake_translate(slides: list[SlideRegions], opts: TranslateOptions):
            out = [SlideRegions(index=1, regions=[slides[0].regions[0].model_copy(update={"text": f"[{opts.target_language}]"})])]
            return out, "google_free"

        with (
            tempfile.TemporaryDirectory() as tmpdir,
            mock.patch("ai_news_translator.pipeline.extract_slides_parallel", return_value=fake_extracted) as ocr_mock,
            mock.patch("ai_news_translator.pipeline.translate_deck", side_effect=_fake_translate),
        ):
            batch = translate_images(
                files=[("1.png", img_bytes)],
                target_languages=["Spanish", "French", "Japanese"],
                jobs_dir=Path(tmpdir),
            )
            self.assertEqual(ocr_mock.call_count, 1)
            self.assertEqual(len(batch.results), 3)
            with zipfile.ZipFile(Path(tmpdir) / batch.batch_id / "batch.zip", "r") as zf:
                self.assertEqual(sorted(zf.namelist()), ["es/slide_01.png", "fr/slide_01.png", "ja/slide_01.png"])

    def test_general_codename_punctuation_and_wrap_fixes(self) -> None:
        from ai_news_translator.renderer import _bridge_divider_line, _tokenize_for_wrap
        from ai_news_translator.translator import _detect_product_codenames, _postprocess_translation

        # Versioned product codenames detected dynamically
        self.assertEqual(
            _detect_product_codenames("Google's Gemini 4 Carbon and GPT 5 Turbo code", ["Google", "Gemini", "GPT"]),
            ["Gemini 4 Carbon", "GPT 5 Turbo"],
        )
        # Added trailing period stripped when original had none
        self.assertEqual(_postprocess_translation("SWIPE FOR MORE", "더 보려면 스와이프하세요.", False), "더 보려면 스와이프하세요")
        self.assertEqual(_postprocess_translation("Done.", "Listo.", False), "Listo.")

        # Katakana word kept whole and Arabic tatweel prefix bound to next word
        ja_tokens, _ = _tokenize_for_wrap("コードがサイバー攻撃")
        self.assertIn("コード", ja_tokens)
        self.assertIn("サイバー", ja_tokens)
        ar_tokens, _ = _tokenize_for_wrap("الخاص بـ GOOGLE في")
        self.assertIn("بـ GOOGLE", ar_tokens)

        # Horizontal divider line automatically reconnected across an erased gap
        img = Image.new("RGB", (300, 80), (0, 0, 0))
        ImageDraw.Draw(img).line([(10, 40), (110, 40)], fill=(255, 255, 255), width=2)
        ImageDraw.Draw(img).line([(190, 40), (290, 40)], fill=(255, 255, 255), width=2)
        _bridge_divider_line(img, (120, 30, 180, 50), font_h=20)
        self.assertGreater(img.getpixel((150, 40))[0], 200)

    def test_universal_font_resolver_handles_unseen_scripts(self) -> None:
        from ai_news_translator.font_matcher import resolve_font_for_text

        inter = "/usr/share/fonts/opentype/inter/Inter-Black.otf"
        if not Path(inter).is_file():
            return

        # Greek is covered by Inter -> keeps exact visually matched font
        el_font, _, el_rtl = resolve_font_for_text("ΚΩΔΙΚΑΣ", inter, is_bold=True)
        self.assertEqual(el_font, inter)
        self.assertFalse(el_rtl)

        # Thai is not in Inter -> dynamically resolves a font covering Thai via fontconfig
        th_font, th_complex, th_rtl = resolve_font_for_text("รหัส", inter, is_bold=True)
        self.assertNotEqual(th_font, inter)
        self.assertTrue(th_complex)
        self.assertFalse(th_rtl)

        # Hebrew -> dynamically resolves font AND auto-detects RTL via unicodedata
        he_font, he_complex, he_rtl = resolve_font_for_text("הקוד נגנב", inter, is_bold=True)
        self.assertNotEqual(he_font, inter)
        self.assertTrue(he_complex)
        self.assertTrue(he_rtl)

    def test_verifier_passes_good_translation_and_flags_bad_ones(self) -> None:
        from ai_news_translator.verifier import verify_line

        orig = "Google's Gemini 4 Carbon code has been stolen in a cyberattack"
        good_es = "EL CÓDIGO GEMINI 4 CARBON DE GOOGLE HA SIDO ROBADO EN UN CIBERATAQUE"
        bad_es = "Hoy hace muy buen tiempo en la playa"

        with mock.patch(
            "ai_news_translator.verifier._run_secondary_check",
            return_value=(
                "El código Gemini 4 Carbon de Google fue robado en un ciberataque",
                "Google's Gemini 4 Carbon code was stolen in a cyberattack",
                "argos",
            ),
        ):
            ok = verify_line(orig, good_es, target_language="Spanish", source_language="en", checker="argos")
            self.assertTrue(ok.passed)
            self.assertGreater(ok.score, 0.75)
            self.assertEqual(ok.missing_terms, [])

        with mock.patch(
            "ai_news_translator.verifier._run_secondary_check",
            return_value=(
                "El código Gemini 4 Carbon de Google fue robado en un ciberataque",
                "Today the weather is very nice at the beach",
                "argos",
            ),
        ):
            bad = verify_line(orig, bad_es, target_language="Spanish", source_language="en", checker="argos")
            self.assertFalse(bad.passed)
            self.assertIn("Gemini 4 Carbon", bad.missing_terms)

    def test_instagram_shortcode_and_missing_token(self) -> None:
        self.assertEqual(parse_shortcode("https://www.instagram.com/p/C9AbCdEf123/"), "C9AbCdEf123")
        self.assertEqual(parse_shortcode("https://www.instagram.com/evolving.ai/p/XYZ123/"), "XYZ123")
        with mock.patch.dict(os.environ, {"INSTAGRAM_ACCESS_TOKEN": ""}, clear=False):
            with self.assertRaises(InstagramFetchError):
                fetch_from_graph_api("17890000000")


if __name__ == "__main__":
    unittest.main()
