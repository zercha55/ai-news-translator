"""100% free slide translator: batched free Google Translate with offline Argos backup."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request

from ai_news_translator.models import SlideRegions, TranslateOptions

LANGUAGE_ISO: dict[str, str] = {
    "auto": "auto",
    "english": "en", "en": "en",
    "spanish": "es", "español": "es", "es": "es",
    "french": "fr", "français": "fr", "fr": "fr",
    "german": "de", "deutsch": "de", "de": "de",
    "portuguese": "pt", "português": "pt", "pt": "pt",
    "japanese": "ja", "日本語": "ja", "ja": "ja", "jp": "ja",
    "korean": "ko", "한국어": "ko", "ko": "ko", "kr": "ko",
    "chinese": "zh-CN", "mandarin": "zh-CN", "中文": "zh-CN", "zh": "zh-CN", "zh-cn": "zh-CN",
    "zh-tw": "zh-TW",
    "italian": "it", "italiano": "it", "it": "it",
    "arabic": "ar", "ar": "ar",
    "hindi": "hi", "hi": "hi",
    "russian": "ru", "ru": "ru",
    "turkish": "tr", "tr": "tr",
    "dutch": "nl", "nl": "nl",
    "polish": "pl", "pl": "pl",
    "vietnamese": "vi", "vi": "vi",
    "indonesian": "id", "id": "id",
    "thai": "th", "th": "th",
    "swedish": "sv", "sv": "sv",
    "ukrainian": "uk", "uk": "uk",
}

DEFAULT_PRESERVE_TERMS: tuple[str, ...] = (
    "Google", "Gemini", "OpenAI", "ChatGPT", "Claude", "Anthropic",
    "Meta", "Llama", "NVIDIA", "Microsoft", "Apple", "DeepSeek",
    "Perplexity", "Grok", "xAI", "Mistral", "LLM", "AGI",
)

# Common English function/content words that should NOT be absorbed as product codenames
_NON_CODENAME_WORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "code", "data",
    "for", "from", "gets", "had", "has", "have", "in", "into", "is", "it", "its",
    "just", "launches", "model", "models", "new", "news", "now", "of", "on", "or",
    "out", "releases", "says", "stolen", "that", "the", "this", "to", "update",
    "was", "were", "will", "with",
})

_SEP = "\n|||SLIDE_SEP|||\n"
_SEP_SPLIT_RE = re.compile(r"\s*\|\|\|\s*SLIDE_SEP\s*\|\|\|\s*")
_TERMINAL_PUNCT_RE = re.compile(r"[.!?\u3002\uff01\uff1f\u0964\u061f]+$")
_ADDED_PERIOD_RE = re.compile(r"[.\u3002\u0964]+$")


class TranslationError(RuntimeError):
    """Raised when both free Google Translate and offline Argos fail."""


def resolve_iso(language: str) -> str:
    cleaned = language.strip().lower()
    return LANGUAGE_ISO.get(cleaned, cleaned)


def resolve_folder_code(language: str) -> str:
    base = resolve_iso(language).split("-", 1)[0]
    return re.sub(r"[^a-z]", "", base)[:3] or "tr"


def translate_deck(
    slides: list[SlideRegions],
    options: TranslateOptions,
) -> tuple[list[SlideRegions], str]:
    """Translate all detected text regions in a deck using free Google Translate -> Argos fallback."""
    try:
        return _translate_google_free(slides, options), "google_free"
    except TranslationError:
        return _translate_argos(slides, options), "argos"


def _effective_terms(user_terms: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for term in [*user_terms, *DEFAULT_PRESERVE_TERMS]:
        key = term.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(term.strip())
    return out


def _detect_product_codenames(text: str, base_terms: list[str]) -> list[str]:
    """Automatically detect multi-word product/version names like 'Gemini 4 Carbon' or 'GPT 5 Turbo'."""
    if not base_terms:
        return []
    brand_alt = "|".join(re.escape(t) for t in sorted(base_terms, key=len, reverse=True))
    # Match: <Brand> <version token like 4 / 4.5 / v2 / R1> <optional codename word>
    pattern = re.compile(
        rf"(?<!\w)(?:{brand_alt})\s+(?:[vVrR]?\d+(?:\.\d+)?)(?:\s+([A-Za-z][A-Za-z0-9-]*))?(?!\w)",
        re.IGNORECASE,
    )
    found: list[str] = []
    for match in pattern.finditer(text):
        codename = match.group(1)
        if codename and codename.lower() not in _NON_CODENAME_WORDS:
            found.append(match.group(0).strip())
    return found


def _protect(text: str, terms: list[str]) -> tuple[str, dict[str, str]]:
    """Replace brand names and detected versioned product codenames with safe MT tokens."""
    dynamic_codenames = _detect_product_codenames(text, terms)
    all_terms = sorted({*dynamic_codenames, *terms}, key=len, reverse=True)

    mapping: dict[str, str] = {}
    out = text
    for i, term in enumerate(all_terms):
        token = f"ZXQTERM{i}ZXQ"
        pat = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        if pat.search(out):
            # Preserve clean title/brand casing from the original match when restoring
            matched = pat.search(out)
            canonical = term if term in terms else (matched.group(0).title() if matched else term)
            out = pat.sub(token, out)
            mapping[token] = canonical
    return out, mapping


def _restore(text: str, mapping: dict[str, str]) -> str:
    out = text
    for token, term in mapping.items():
        out = re.sub(re.escape(token), term, out, flags=re.IGNORECASE)
    return out


def _normalize_for_mt(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if letters and all(c.isupper() for c in letters) and len(text.split()) >= 2:
        return text.capitalize()
    return text


def _postprocess_translation(orig: str, translated: str, force_upper: bool) -> str:
    """Match original ALL-CAPS style and avoid spurious periods added by machine translation."""
    cleaned = translated.strip()
    if not _TERMINAL_PUNCT_RE.search(orig.strip()):
        cleaned = _ADDED_PERIOD_RE.sub("", cleaned).strip()

    letters = [c for c in orig if c.isalpha()]
    if force_upper or (letters and all(c.isupper() for c in letters)):
        cleaned = cleaned.upper()
    return cleaned


def _translate_google_free(slides: list[SlideRegions], options: TranslateOptions) -> list[SlideRegions]:
    src = resolve_iso(options.source_language)
    dst = resolve_iso(options.target_language)
    terms = _effective_terms(options.preserve_terms)

    slots: list[tuple[int, int, str, bool]] = []
    protected_lines: list[str] = []
    term_maps: list[dict[str, str]] = []

    for s_idx, slide in enumerate(slides):
        for r_idx, reg in enumerate(slide.regions):
            if reg.is_small_badge:
                continue
            p_line, p_map = _protect(_normalize_for_mt(reg.text), terms)
            slots.append((s_idx, r_idx, reg.text, reg.is_all_caps))
            protected_lines.append(p_line)
            term_maps.append(p_map)

    if protected_lines:
        joined = _SEP.join(protected_lines)
        if len(joined) <= 3500:
            raw = _call_google_endpoint(joined, src, dst)
            parts = [p.strip() for p in _SEP_SPLIT_RE.split(raw)]
            if len(parts) == len(protected_lines):
                translated_list = [_restore(p, m) for p, m in zip(parts, term_maps)]
            else:
                translated_list = [
                    _restore(_call_google_endpoint(p, src, dst).strip(), m)
                    for p, m in zip(protected_lines, term_maps)
                ]
        else:
            translated_list = [
                _restore(_call_google_endpoint(p, src, dst).strip(), m)
                for p, m in zip(protected_lines, term_maps)
            ]
    else:
        translated_list = []

    regions_copy = [[r.model_copy() for r in s.regions] for s in slides]
    for (s_idx, r_idx, orig_text, force_upper), tr_text in zip(slots, translated_list):
        regions_copy[s_idx][r_idx].text = _postprocess_translation(orig_text, tr_text, force_upper)

    for regs in regions_copy:
        for reg in regs:
            if reg.is_small_badge:
                reg.text = options.brand_handle.upper() if options.brand_handle else ""

    return [SlideRegions(index=s.index, regions=regions_copy[i]) for i, s in enumerate(slides)]


def _call_google_endpoint(text: str, src: str, dst: str) -> str:
    query = urllib.parse.urlencode({"client": "gtx", "sl": src, "tl": dst, "dt": "t", "q": text})
    req = urllib.request.Request(
        f"https://translate.googleapis.com/translate_a/single?{query}",
        headers={"User-Agent": "Mozilla/5.0 (compatible; ai-news-translator/0.3)"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return "".join(chunk[0] for chunk in data[0] if chunk and chunk[0])
    except (urllib.error.URLError, json.JSONDecodeError, IndexError, TypeError) as exc:
        raise TranslationError(f"Free Google Translate failed: {exc}") from exc


def _translate_argos(slides: list[SlideRegions], options: TranslateOptions) -> list[SlideRegions]:
    try:
        import argostranslate.package as argos_pkg
        import argostranslate.translate as argos_tr
    except ImportError as exc:
        raise TranslationError("Offline Argos fallback is not installed.") from exc

    src = resolve_iso(options.source_language)
    src = "en" if src == "auto" else src.split("-", 1)[0]
    dst = resolve_iso(options.target_language).split("-", 1)[0]
    terms = _effective_terms(options.preserve_terms)

    if src != dst:
        installed = argos_tr.get_installed_languages()
        src_lang = next((l for l in installed if l.code == src), None)
        if not (src_lang and any(t.to_lang.code == dst for t in src_lang.translations_from)):
            try:
                argos_pkg.update_package_index()
                pkg = next(
                    (p for p in argos_pkg.get_available_packages() if p.from_code == src and p.to_code == dst),
                    None,
                )
                if pkg is None:
                    raise TranslationError(f"No offline Argos package for {src}->{dst}.")
                argos_pkg.install_from_path(pkg.download())
            except TranslationError:
                raise
            except Exception as exc:
                raise TranslationError(f"Argos install failed: {exc}") from exc

    out: list[SlideRegions] = []
    for slide in slides:
        new_regs = []
        for reg in slide.regions:
            copy = reg.model_copy()
            if copy.is_small_badge:
                copy.text = options.brand_handle.upper() if options.brand_handle else ""
            elif src != dst:
                p_line, p_map = _protect(_normalize_for_mt(copy.text), terms)
                translated = argos_tr.translate(p_line, src, dst)
                copy.text = _postprocess_translation(copy.text, _restore(translated, p_map), copy.is_all_caps)
            new_regs.append(copy)
        out.append(SlideRegions(index=slide.index, regions=new_regs))
    return out
