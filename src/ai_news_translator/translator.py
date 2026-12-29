"""Stage 2: Deck-aware slide translation with free no-key, offline, and AI providers."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Protocol

from ai_news_translator.models import SlideContent, TranslationParams


class TranslationError(RuntimeError):
    """Raised when a translation provider fails."""


class Translator(Protocol):
    """Interface for slide deck translation backends."""

    provider_name: str

    def translate_slides(
        self,
        slides: list[SlideContent],
        params: TranslationParams,
    ) -> list[SlideContent]:
        """Translate all slides in a deck while keeping terminology consistent."""
        ...


_LANGUAGE_ISO_MAP: dict[str, str] = {
    "auto": "auto",
    "english": "en",
    "en": "en",
    "spanish": "es",
    "español": "es",
    "es": "es",
    "french": "fr",
    "français": "fr",
    "fr": "fr",
    "german": "de",
    "deutsch": "de",
    "de": "de",
    "portuguese": "pt",
    "português": "pt",
    "pt": "pt",
    "japanese": "ja",
    "日本語": "ja",
    "ja": "ja",
    "jp": "ja",
    "korean": "ko",
    "한국어": "ko",
    "ko": "ko",
    "kr": "ko",
    "chinese": "zh-CN",
    "mandarin": "zh-CN",
    "中文": "zh-CN",
    "zh": "zh-CN",
    "zh-cn": "zh-CN",
    "zh-tw": "zh-TW",
    "italian": "it",
    "italiano": "it",
    "it": "it",
    "arabic": "ar",
    "ar": "ar",
    "hindi": "hi",
    "hi": "hi",
    "russian": "ru",
    "ru": "ru",
    "turkish": "tr",
    "tr": "tr",
    "dutch": "nl",
    "nl": "nl",
    "polish": "pl",
    "pl": "pl",
    "vietnamese": "vi",
    "vi": "vi",
    "indonesian": "id",
    "id": "id",
    "thai": "th",
    "th": "th",
    "swedish": "sv",
    "sv": "sv",
    "ukrainian": "uk",
    "uk": "uk",
}


def resolve_iso_language(language: str) -> str:
    """Convert a language name or code to a lowercase ISO code (e.g. 'Spanish' -> 'es')."""
    cleaned = language.strip().lower()
    if cleaned in _LANGUAGE_ISO_MAP:
        return _LANGUAGE_ISO_MAP[cleaned]
    return cleaned


def resolve_language_code(language: str) -> str:
    """Normalize a language name or code to a short uppercase tag for badges."""
    iso = resolve_iso_language(language)
    base = iso.split("-", 1)[0]
    cleaned = re.sub(r"[^A-Za-z]", "", base)[:3].upper()
    return cleaned or "TR"


DEFAULT_PRESERVE_TERMS: tuple[str, ...] = (
    "Google",
    "Gemini",
    "OpenAI",
    "ChatGPT",
    "Claude",
    "Anthropic",
    "Meta",
    "Llama",
    "NVIDIA",
    "Microsoft",
    "Apple",
    "DeepSeek",
    "Perplexity",
    "Grok",
    "xAI",
    "Mistral",
    "LLM",
    "AGI",
)


def _effective_preserve_terms(user_terms: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for term in [*user_terms, *DEFAULT_PRESERVE_TERMS]:
        key = term.strip().lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(term.strip())
    return merged


def _protect_terms(text: str, preserve_terms: list[str]) -> tuple[str, dict[str, str]]:
    """Replace brand/AI terms with safe tokens before machine translation."""
    placeholders: dict[str, str] = {}
    protected = text
    for i, term in enumerate(sorted(preserve_terms, key=len, reverse=True)):
        token = f"ZXQTERM{i}ZXQ"
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        if pattern.search(protected):
            protected = pattern.sub(token, protected)
            placeholders[token] = term
    return protected, placeholders


def _restore_terms(text: str, placeholders: dict[str, str]) -> str:
    restored = text
    for token, original_term in placeholders.items():
        restored = re.sub(re.escape(token), original_term, restored, flags=re.IGNORECASE)
    return restored


def _apply_case_style(original: str, translated: str, force_upper: bool = False) -> str:
    letters = [ch for ch in original if ch.isalpha()]
    if force_upper or (letters and all(ch.isupper() for ch in letters)):
        return translated.upper()
    return translated


class FreeGoogleTranslator:
    """No-API-key translator using the free Google Translate web endpoint.

    Batches all lines/regions of a deck into a single request per target language
    to minimize request count and avoid rate limits.
    """

    provider_name = "google_free"
    _SEPARATOR = "\n|||SLIDE_LINE|||\n"

    def translate_slides(
        self,
        slides: list[SlideContent],
        params: TranslationParams,
    ) -> list[SlideContent]:
        src = resolve_iso_language(params.source_language)
        dst = resolve_iso_language(params.target_language)
        preserve = _effective_preserve_terms(params.preserve_terms)

        flat_lines: list[str] = []
        slots: list[tuple[int, str, int, bool]] = []
        for s_idx, slide in enumerate(slides):
            flat_lines.append(slide.headline)
            slots.append((s_idx, "headline", 0, False))
            for b_idx, line in enumerate(slide.body_lines):
                flat_lines.append(line)
                slots.append((s_idx, "body", b_idx, False))
            if slide.footer_note:
                flat_lines.append(slide.footer_note)
                slots.append((s_idx, "footer", 0, False))
            for r_idx, region in enumerate(slide.regions):
                if region.is_small_badge:
                    continue
                flat_lines.append(region.text)
                slots.append((s_idx, "region", r_idx, region.is_all_caps))

        # Translate sentence-cased copy for ALL-CAPS inputs so Google Translate parses grammar accurately
        normalized_inputs = [
            line.capitalize() if (all(ch.isupper() for ch in line if ch.isalpha()) and len(line.split()) >= 2) else line
            for line in flat_lines
        ]
        translated_lines = self._translate_lines(normalized_inputs, src, dst, preserve)

        headlines = [s.headline for s in slides]
        bodies = [list(s.body_lines) for s in slides]
        footers = [s.footer_note for s in slides]
        regions_list = [list(s.regions) for s in slides]

        for (s_idx, kind, item_idx, force_upper), orig, translated in zip(slots, flat_lines, translated_lines):
            styled = _apply_case_style(orig, translated, force_upper=force_upper)
            if kind == "headline":
                headlines[s_idx] = styled
            elif kind == "body":
                bodies[s_idx][item_idx] = styled
            elif kind == "footer":
                footers[s_idx] = styled
            elif kind == "region":
                regions_list[s_idx][item_idx] = regions_list[s_idx][item_idx].model_copy(
                    update={"text": styled}
                )

        # Replace small source brand badge with user's brand_handle if provided
        for s_idx, regs in enumerate(regions_list):
            for r_idx, reg in enumerate(regs):
                if reg.is_small_badge:
                    new_text = params.brand_handle.upper() if params.brand_handle else ""
                    regions_list[s_idx][r_idx] = reg.model_copy(update={"text": new_text})

        return [
            SlideContent(
                index=slide.index,
                headline=headlines[i],
                body_lines=bodies[i],
                footer_note=footers[i],
                regions=regions_list[i],
            )
            for i, slide in enumerate(slides)
        ]

    def _translate_lines(
        self,
        lines: list[str],
        src: str,
        dst: str,
        preserve_terms: list[str],
    ) -> list[str]:
        if not lines:
            return []

        protected_lines: list[str] = []
        term_maps: list[dict[str, str]] = []
        for line in lines:
            p_line, p_map = _protect_terms(line, preserve_terms)
            protected_lines.append(p_line)
            term_maps.append(p_map)

        # Try one batched call first to stay gentle on rate limits; fall back per-line if separator shifts.
        joined = self._SEPARATOR.join(protected_lines)
        if len(joined) <= 3500:
            translated_joined = self._call_google_translate(joined, src, dst)
            parts = [part.strip() for part in re.split(r"\s*\|\|\|\s*SLIDE_LINE\s*\|\|\|\s*", translated_joined)]
            if len(parts) == len(lines):
                return [_restore_terms(part, p_map) for part, p_map in zip(parts, term_maps)]

        return [
            _restore_terms(self._call_google_translate(p_line, src, dst).strip(), p_map)
            for p_line, p_map in zip(protected_lines, term_maps)
        ]

    def _call_google_translate(self, text: str, src: str, dst: str) -> str:
        query = urllib.parse.urlencode(
            {
                "client": "gtx",
                "sl": src,
                "tl": dst,
                "dt": "t",
                "q": text,
            }
        )
        url = f"https://translate.googleapis.com/translate_a/single?{query}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; ai-news-translator/0.2)"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, json.JSONDecodeError) as exc:
            raise TranslationError(f"Free Google Translate request failed: {exc}") from exc

        try:
            return "".join(chunk[0] for chunk in data[0] if chunk and chunk[0])
        except (IndexError, TypeError) as exc:
            raise TranslationError("Unexpected response from free Google Translate.") from exc


class ArgosTranslator:
    """Offline local neural translator powered by argostranslate (zero API key)."""

    provider_name = "argos"

    def translate_slides(
        self,
        slides: list[SlideContent],
        params: TranslationParams,
    ) -> list[SlideContent]:
        try:
            import argostranslate.package as argos_pkg
            import argostranslate.translate as argos_tr
        except ImportError as exc:
            raise TranslationError("argostranslate is not installed.") from exc

        src = resolve_iso_language(params.source_language)
        if src == "auto":
            src = "en"
        dst = resolve_iso_language(params.target_language).split("-", 1)[0]
        preserve = _effective_preserve_terms(params.preserve_terms)

        if src == dst:
            return slides

        self._ensure_language_package(argos_pkg, argos_tr, src, dst)

        def _tr(text: str, force_upper: bool = False) -> str:
            norm = (
                text.capitalize()
                if (all(ch.isupper() for ch in text if ch.isalpha()) and len(text.split()) >= 2)
                else text
            )
            protected, p_map = _protect_terms(norm, preserve)
            translated = argos_tr.translate(protected, src, dst)
            return _apply_case_style(text, _restore_terms(translated, p_map), force_upper=force_upper)

        out: list[SlideContent] = []
        for slide in slides:
            new_regions = []
            for reg in slide.regions:
                if reg.is_small_badge:
                    new_text = params.brand_handle.upper() if params.brand_handle else ""
                else:
                    new_text = _tr(reg.text, force_upper=reg.is_all_caps)
                new_regions.append(reg.model_copy(update={"text": new_text}))

            out.append(
                SlideContent(
                    index=slide.index,
                    headline=_tr(slide.headline),
                    body_lines=[_tr(line) for line in slide.body_lines],
                    footer_note=_tr(slide.footer_note) if slide.footer_note else None,
                    regions=new_regions,
                )
            )
        return out

    def _ensure_language_package(self, argos_pkg, argos_tr, src: str, dst: str) -> None:
        installed = argos_tr.get_installed_languages()
        src_lang = next((lang for lang in installed if lang.code == src), None)
        if src_lang and any(t.to_lang.code == dst for t in src_lang.translations_from):
            return

        try:
            argos_pkg.update_package_index()
            available = argos_pkg.get_available_packages()
            match = next(
                (pkg for pkg in available if pkg.from_code == src and pkg.to_code == dst),
                None,
            )
            if match is None:
                raise TranslationError(f"No offline Argos language package available for {src} -> {dst}.")
            argos_pkg.install_from_path(match.download())
        except TranslationError:
            raise
        except Exception as exc:
            raise TranslationError(f"Failed to install Argos package {src}->{dst}: {exc}") from exc


class FallbackTranslator:
    """Try primary free translator (Google Translate) and fall back to offline Argos if blocked."""

    def __init__(self, primary: Translator, fallback: Translator) -> None:
        self.primary = primary
        self.fallback = fallback
        self.provider_name = primary.provider_name

    def translate_slides(
        self,
        slides: list[SlideContent],
        params: TranslationParams,
    ) -> list[SlideContent]:
        try:
            result = self.primary.translate_slides(slides, params)
            self.provider_name = self.primary.provider_name
            return result
        except TranslationError:
            result = self.fallback.translate_slides(slides, params)
            self.provider_name = self.fallback.provider_name
            return result


class GeminiTranslator:
    """Translates full slide decks via the Gemini REST API (requires GEMINI_API_KEY)."""

    provider_name = "gemini"

    def __init__(self, api_key: str, model: str | None = None) -> None:
        self.api_key = api_key
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    def translate_slides(
        self,
        slides: list[SlideContent],
        params: TranslationParams,
    ) -> list[SlideContent]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        payload = {
            "contents": [{"parts": [{"text": _build_translation_prompt(slides, params)}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        raw = _post_json(url, payload, headers={"x-goog-api-key": self.api_key})
        try:
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise TranslationError("Gemini returned an unexpected translation payload.") from exc
        return _parse_translated_slides(parsed, slides)


class OpenAITranslator:
    """Translates full slide decks via the OpenAI Chat Completions API (requires OPENAI_API_KEY)."""

    provider_name = "openai"

    def __init__(self, api_key: str, model: str | None = None) -> None:
        self.api_key = api_key
        self.model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def translate_slides(
        self,
        slides: list[SlideContent],
        params: TranslationParams,
    ) -> list[SlideContent]:
        payload = {
            "model": self.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert social-media news localizer. "
                        "Always respond with strict JSON matching the requested schema."
                    ),
                },
                {"role": "user", "content": _build_translation_prompt(slides, params)},
            ],
        }
        raw = _post_json(
            "https://api.openai.com/v1/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            text = raw["choices"][0]["message"]["content"]
            parsed = json.loads(text)
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise TranslationError("OpenAI returned an unexpected translation payload.") from exc
        return _parse_translated_slides(parsed, slides)


class DemoTranslator:
    """Offline translator for deterministic unit tests without network or model downloads."""

    provider_name = "demo"

    _PHRASE_MAPS: dict[str, dict[str, str]] = {
        "ES": {
            "breaking ai news": "Últimas noticias de IA",
            "ai news": "Noticias de IA",
            "key takeaways": "Puntos clave",
            "what changed": "Qué cambió",
            "why it matters": "Por qué importa",
            "follow for daily ai updates": "Síguenos para noticias diarias de IA",
            "faster reasoning": "Razonamiento más rápido",
            "lower cost": "Menor costo",
            "available today": "Disponible hoy",
        },
        "FR": {
            "breaking ai news": "Dernières actus IA",
            "ai news": "Actus IA",
            "key takeaways": "Points clés",
            "what changed": "Ce qui change",
            "why it matters": "Pourquoi c'est important",
            "follow for daily ai updates": "Suivez-nous pour l'actu IA quotidienne",
            "faster reasoning": "Raisonnement plus rapide",
            "lower cost": "Coût réduit",
            "available today": "Disponible aujourd'hui",
        },
        "JA": {
            "breaking ai news": "AI最新ニュース速報",
            "ai news": "AIニュース",
            "key takeaways": "重要ポイント",
            "what changed": "主な変更点",
            "why it matters": "なぜ重要なのか",
            "follow for daily ai updates": "毎日のAIニュースをフォロー",
            "faster reasoning": "より高速な推論",
            "lower cost": "低コスト化",
            "available today": "本日より提供開始",
        },
        "DE": {
            "breaking ai news": "Aktuelle KI-News",
            "ai news": "KI-News",
            "key takeaways": "Wichtigste Erkenntnisse",
            "what changed": "Was sich geändert hat",
            "why it matters": "Warum das wichtig ist",
            "follow for daily ai updates": "Folge für tägliche KI-Updates",
        },
        "PT": {
            "breaking ai news": "Últimas notícias de IA",
            "ai news": "Notícias de IA",
            "key takeaways": "Principais destaques",
            "what changed": "O que mudou",
            "why it matters": "Por que isso importa",
            "follow for daily ai updates": "Siga para atualizações diárias de IA",
        },
    }

    def translate_slides(
        self,
        slides: list[SlideContent],
        params: TranslationParams,
    ) -> list[SlideContent]:
        lang_code = resolve_language_code(params.target_language)
        return [
            SlideContent(
                index=slide.index,
                headline=self._translate_line(slide.headline, lang_code, params.preserve_terms),
                body_lines=[
                    self._translate_line(line, lang_code, params.preserve_terms)
                    for line in slide.body_lines
                ],
                footer_note=(
                    self._translate_line(slide.footer_note, lang_code, params.preserve_terms)
                    if slide.footer_note
                    else None
                ),
            )
            for slide in slides
        ]

    def _translate_line(self, text: str, lang_code: str, preserve_terms: list[str]) -> str:
        protected, placeholders = _protect_terms(text, preserve_terms)
        phrase_map = self._PHRASE_MAPS.get(lang_code, {})
        lowered = protected.strip().lower()
        if lowered in phrase_map:
            result = phrase_map[lowered]
        else:
            replaced = protected
            matched_any = False
            for src, dst in phrase_map.items():
                pat = re.compile(re.escape(src), re.IGNORECASE)
                if pat.search(replaced):
                    replaced = pat.sub(dst, replaced)
                    matched_any = True
            result = replaced if matched_any else f"[{lang_code}] {replaced}"

        return _restore_terms(result, placeholders)


def get_translator(provider: str = "auto") -> Translator:
    """Resolve the active translator backend based on explicit preference and env vars."""
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

    if provider == "gemini":
        if not gemini_key:
            raise TranslationError("GEMINI_API_KEY is not set.")
        return GeminiTranslator(gemini_key)
    if provider == "openai":
        if not openai_key:
            raise TranslationError("OPENAI_API_KEY is not set.")
        return OpenAITranslator(openai_key)
    if provider == "google_free":
        return FreeGoogleTranslator()
    if provider == "argos":
        return ArgosTranslator()
    if provider == "demo":
        return DemoTranslator()

    if gemini_key:
        return GeminiTranslator(gemini_key)
    if openai_key:
        return OpenAITranslator(openai_key)
    return FallbackTranslator(FreeGoogleTranslator(), ArgosTranslator())


def active_provider_name() -> str:
    """Return the provider name that 'auto' will currently select."""
    return get_translator("auto").provider_name


def _build_translation_prompt(slides: list[SlideContent], params: TranslationParams) -> str:
    source_desc = (
        "auto-detect the source language"
        if params.source_language.lower() == "auto"
        else f"translate from {params.source_language}"
    )
    preserve_block = (
        f"Keep these exact terms untranslated: {', '.join(params.preserve_terms)}."
        if params.preserve_terms
        else "Keep product names, model names, and acronyms natural for tech readers."
    )
    tone_guidance = {
        "social_news": "Punchy, concise social-media news headlines and scannable bullets that fit comfortably on carousel slides.",
        "faithful": "Accurate and faithful to the original wording and structure.",
        "casual": "Friendly, conversational tone suitable for Instagram/TikTok audiences.",
        "professional": "Clear, authoritative tone suitable for LinkedIn/executive audiences.",
    }[params.tone.value]

    deck_json = json.dumps([slide.model_dump() for slide in slides], ensure_ascii=False, indent=2)
    return (
        f"Task: {source_desc} into {params.target_language}.\n"
        f"Tone: {tone_guidance}\n"
        f"{preserve_block}\n"
        f"Keep the exact same slide count ({len(slides)}) and slide indices.\n"
        'Return strict JSON with schema: {"slides": [{"index": int, "headline": string, '
        '"body_lines": [string], "footer_note": string or null}]}.\n\n'
        f"Input slides:\n{deck_json}"
    )


def _parse_translated_slides(parsed: dict, originals: list[SlideContent]) -> list[SlideContent]:
    raw_slides = parsed.get("slides")
    if not isinstance(raw_slides, list) or len(raw_slides) != len(originals):
        raise TranslationError(
            f"Expected {len(originals)} translated slides, received "
            f"{len(raw_slides) if isinstance(raw_slides, list) else 'invalid payload'}."
        )
    translated: list[SlideContent] = []
    for orig, item in zip(originals, raw_slides):
        translated.append(
            SlideContent(
                index=orig.index,
                headline=(str(item.get("headline") or orig.headline)).strip(),
                body_lines=[str(line).strip() for line in item.get("body_lines", []) if str(line).strip()],
                footer_note=item.get("footer_note") or None,
            )
        )
    return translated


def _post_json(url: str, payload: dict, headers: dict[str, str] | None = None) -> dict:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise TranslationError(f"Translation API request failed: {exc}") from exc
