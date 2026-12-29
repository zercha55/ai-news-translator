"""Stage 2: Deck-aware slide translation with pluggable AI providers and offline demo fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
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


def resolve_language_code(language: str) -> str:
    """Normalize a language name or code to a short uppercase tag for badges."""
    cleaned = language.strip().lower()
    mapping = {
        "english": "EN",
        "en": "EN",
        "spanish": "ES",
        "español": "ES",
        "es": "ES",
        "french": "FR",
        "français": "FR",
        "fr": "FR",
        "german": "DE",
        "deutsch": "DE",
        "de": "DE",
        "portuguese": "PT",
        "português": "PT",
        "pt": "PT",
        "japanese": "JA",
        "日本語": "JA",
        "ja": "JA",
        "jp": "JA",
        "korean": "KO",
        "한국어": "KO",
        "ko": "KO",
        "kr": "KO",
        "chinese": "ZH",
        "mandarin": "ZH",
        "中文": "ZH",
        "zh": "ZH",
        "italian": "IT",
        "italiano": "IT",
        "it": "IT",
        "arabic": "AR",
        "ar": "AR",
        "hindi": "HI",
        "hi": "HI",
    }
    if cleaned in mapping:
        return mapping[cleaned]
    return re.sub(r"[^A-Za-z]", "", cleaned)[:3].upper() or "TR"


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
    """Offline translator for local/CI testing without external API keys.

    Applies lightweight phrase translations for common AI-news copy in several
    languages while honoring `preserve_terms`, and tags any unmapped sentences
    with the target language code so layout & formatting can be verified end-to-end.
    """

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
        placeholders: dict[str, str] = {}
        protected = text
        for i, term in enumerate(sorted(preserve_terms, key=len, reverse=True)):
            token = f"__TERM_{i}__"
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            if pattern.search(protected):
                protected = pattern.sub(token, protected)
                placeholders[token] = term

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

        for token, original_term in placeholders.items():
            result = result.replace(token, original_term)
        return result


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
    if provider == "demo":
        return DemoTranslator()

    if gemini_key:
        return GeminiTranslator(gemini_key)
    if openai_key:
        return OpenAITranslator(openai_key)
    return DemoTranslator()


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
