"""Cross-engine translation verifier: checks Google Translate against Argos and/or Wikimedia MinT."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from difflib import SequenceMatcher
from typing import Literal

from ai_news_translator.models import LineVerification, SlideRegions, VerificationResult
from ai_news_translator.translator import (
    DEFAULT_PRESERVE_TERMS,
    TranslationError,
    _detect_product_codenames,
    _effective_terms,
    _normalize_for_mt,
    _protect,
    _restore,
    resolve_iso,
)

CheckerMode = Literal["auto", "argos", "mint"]

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def verify_line(
    original_text: str,
    translated_text: str,
    target_language: str,
    source_language: str = "en",
    preserve_terms: list[str] | None = None,
    checker: CheckerMode = "auto",
    threshold: float = 0.55,
) -> LineVerification:
    """Verify a translated line against an independent second engine (Argos and/or Wikimedia MinT)."""
    src = resolve_iso(source_language)
    src = "en" if src == "auto" else src
    dst = resolve_iso(target_language)

    base_terms = _effective_terms(preserve_terms or [])
    expected_terms = _expected_preserved_terms(original_text, base_terms)
    missing_terms = [t for t in expected_terms if t.lower() not in translated_text.lower()]

    secondary_text, back_text, engine_used = _run_secondary_check(
        original_text=original_text,
        translated_text=translated_text,
        src=src,
        dst=dst,
        base_terms=base_terms,
        checker=checker,
    )

    cross_sim = text_similarity(translated_text, secondary_text)
    back_sim = text_similarity(original_text, back_text) if back_text else cross_sim
    # Blend both signals: high back-translation catches valid phrasing differences; cross-sim catches direct match
    score = round((max(cross_sim, back_sim) * 0.65) + (min(cross_sim, back_sim) * 0.35), 3)

    warnings: list[str] = []
    if not translated_text.strip():
        warnings.append("Translated text is empty.")
    if missing_terms:
        warnings.append(f"Missing protected terms: {', '.join(missing_terms)}")
    if score < threshold:
        warnings.append(f"Low agreement ({score:.2f} < {threshold:.2f}) with {engine_used}.")

    passed = bool(translated_text.strip()) and not missing_terms and score >= threshold
    return LineVerification(
        original_text=original_text,
        primary_text=translated_text,
        secondary_text=secondary_text,
        back_translated_text=back_text,
        secondary_engine=engine_used,
        cross_similarity=round(cross_sim, 3),
        back_similarity=round(back_sim, 3),
        score=score,
        missing_terms=missing_terms,
        passed=passed,
        warnings=warnings,
    )


def verify_deck(
    original_slides: list[SlideRegions],
    translated_slides: list[SlideRegions],
    target_language: str,
    source_language: str = "en",
    preserve_terms: list[str] | None = None,
    checker: CheckerMode = "auto",
    threshold: float = 0.55,
) -> VerificationResult:
    """Verify every translated text region across an entire slide deck in parallel."""
    from concurrent.futures import ThreadPoolExecutor

    pairs = [
        (orig_reg.text, tr_reg.text)
        for orig_slide, tr_slide in zip(original_slides, translated_slides)
        for orig_reg, tr_reg in zip(orig_slide.regions, tr_slide.regions)
        if not orig_reg.is_small_badge and orig_reg.text.strip()
    ]

    def _check(pair: tuple[str, str]) -> LineVerification:
        return verify_line(
            original_text=pair[0],
            translated_text=pair[1],
            target_language=target_language,
            source_language=source_language,
            preserve_terms=preserve_terms,
            checker=checker,
            threshold=threshold,
        )

    if len(pairs) <= 1:
        checks = [_check(p) for p in pairs]
    else:
        with ThreadPoolExecutor(max_workers=min(6, len(pairs))) as pool:
            checks = list(pool.map(_check, pairs))

    avg_score = round(sum(c.score for c in checks) / len(checks), 3) if checks else 1.0
    engines = sorted({c.secondary_engine for c in checks})
    return VerificationResult(
        target_language=target_language,
        secondary_engine=", ".join(engines) if engines else checker,
        threshold=threshold,
        average_score=avg_score,
        passed=all(c.passed for c in checks),
        lines=checks,
    )


def text_similarity(a: str, b: str) -> float:
    """Script-agnostic similarity combining char 3-gram Dice, word Jaccard, and sequence ratio."""
    na = _normalize_compare(a)
    nb = _normalize_compare(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0

    seq = SequenceMatcher(None, na, nb).ratio()

    # Character n-gram Dice works across spaceless scripts (CJK, Thai) and inflected scripts
    n = 2 if min(len(na), len(nb)) < 8 else 3
    ga = {na[i : i + n] for i in range(max(1, len(na) - n + 1))}
    gb = {nb[i : i + n] for i in range(max(1, len(nb) - n + 1))}
    dice = (2.0 * len(ga & gb)) / (len(ga) + len(gb)) if (ga and gb) else 0.0

    wa = set(_WORD_RE.findall(na))
    wb = set(_WORD_RE.findall(nb))
    jaccard = len(wa & wb) / len(wa | wb) if (wa and wb) else dice

    return max(0.0, min(1.0, (dice * 0.45) + (seq * 0.35) + (jaccard * 0.20)))


def _normalize_compare(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _expected_preserved_terms(original: str, base_terms: list[str]) -> list[str]:
    codenames = _detect_product_codenames(original, base_terms)
    found: list[str] = []
    seen: set[str] = set()
    for term in [*codenames, *base_terms]:
        pat = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        if pat.search(original) and term.lower() not in seen:
            # Skip sub-brand if already covered by a longer detected codename
            if any(term.lower() != c.lower() and term.lower() in c.lower() for c in codenames):
                continue
            seen.add(term.lower())
            found.append(term)
    return found


def _run_secondary_check(
    original_text: str,
    translated_text: str,
    src: str,
    dst: str,
    base_terms: list[str],
    checker: CheckerMode,
) -> tuple[str, str | None, str]:
    """Translate via Argos and/or Wikimedia MinT (NLLB-200) for independent verification."""
    # 'auto': prefer Argos if language pair is installed locally, else Wikimedia MinT (fast, 200+ langs)
    if checker == "argos":
        sec = _argos_translate_one(original_text, src, dst, base_terms)
        back = _try_argos_back(translated_text, dst, src)
        return sec, back, "argos"

    if checker == "mint":
        sec = _mint_translate_one(original_text, src, dst, base_terms)
        back = _try_mint_back(translated_text, dst, src)
        return sec, back, "wikimedia_mint"

    # auto mode: use local Argos immediately if pair is already installed; otherwise use fast Wikimedia MinT
    if _argos_pair_installed(src, dst):
        sec = _argos_translate_one(original_text, src, dst, base_terms)
        back = _try_argos_back(translated_text, dst, src) or _try_mint_back(translated_text, dst, src)
        return sec, back, "argos"

    try:
        sec = _mint_translate_one(original_text, src, dst, base_terms)
        back = _try_mint_back(translated_text, dst, src)
        return sec, back, "wikimedia_mint"
    except TranslationError:
        return "", None, "unavailable"


def _argos_pair_installed(src: str, dst: str) -> bool:
    try:
        import argostranslate.translate as argos_tr
    except ImportError:
        return False
    s_code, d_code = src.split("-", 1)[0], dst.split("-", 1)[0]
    installed = argos_tr.get_installed_languages()
    src_lang = next((l for l in installed if l.code == s_code), None)
    return bool(src_lang and any(t.to_lang.code == d_code for t in src_lang.translations_from))


def _argos_translate_one(text: str, src: str, dst: str, base_terms: list[str]) -> str:
    try:
        import argostranslate.package as argos_pkg
        import argostranslate.translate as argos_tr
    except ImportError as exc:
        raise TranslationError("argostranslate is not installed.") from exc

    s_code, d_code = src.split("-", 1)[0], dst.split("-", 1)[0]
    if s_code == d_code:
        return text

    if not _argos_pair_installed(s_code, d_code):
        argos_pkg.update_package_index()
        pkg = next(
            (p for p in argos_pkg.get_available_packages() if p.from_code == s_code and p.to_code == d_code),
            None,
        )
        if pkg is None:
            raise TranslationError(f"Argos has no package for {s_code}->{d_code}.")
        argos_pkg.install_from_path(pkg.download())

    p_line, p_map = _protect(_normalize_for_mt(text), base_terms)
    return _restore(argos_tr.translate(p_line, s_code, d_code), p_map)


def _try_argos_back(text: str, src: str, dst: str) -> str | None:
    if not _argos_pair_installed(src, dst):
        return None
    try:
        return _argos_translate_one(text, src, dst, list(DEFAULT_PRESERVE_TERMS))
    except Exception:
        return None


def _mint_lang(code: str) -> str:
    return {"zh-cn": "zh", "zh-tw": "zh"}.get(code.lower(), code.split("-", 1)[0].lower())


def _mint_translate_one(text: str, src: str, dst: str, base_terms: list[str]) -> str:
    p_line, p_map = _protect(_normalize_for_mt(text), base_terms)
    payload = {
        "format": "text",
        "source_language": _mint_lang(src),
        "target_language": _mint_lang(dst),
        "content": p_line,
    }
    req = urllib.request.Request(
        "https://translate.wmcloud.org/api/translate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "ai-news-translator/0.3"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return _restore(str(data["translation"]).strip(), p_map)
    except (urllib.error.URLError, KeyError, json.JSONDecodeError) as exc:
        raise TranslationError(f"Wikimedia MinT request failed: {exc}") from exc


def _try_mint_back(text: str, src: str, dst: str) -> str | None:
    try:
        return _mint_translate_one(text, src, dst, list(DEFAULT_PRESERVE_TERMS))
    except TranslationError:
        return None
