"""Data models for AI News Translator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TextRegion(BaseModel):
    """Detected text block on a slide image with geometry and visual style."""

    bbox: tuple[int, int, int, int]
    text: str
    font_height: int = Field(default=36, ge=8)
    line_step: int | None = None
    align: Literal["left", "center"] = "center"
    is_all_caps: bool = False
    is_small_badge: bool = False
    word_samples: list[tuple[tuple[int, int, int, int], str]] = Field(
        default_factory=list,
        exclude=True,
    )
    matched_font: str | None = None


class SlideRegions(BaseModel):
    """All detected text regions on one slide."""

    index: int = Field(..., ge=1)
    regions: list[TextRegion] = Field(default_factory=list)


class TranslateOptions(BaseModel):
    """Parameters for translating slide images."""

    target_language: str = Field(..., min_length=2)
    source_language: str = "auto"
    brand_handle: str | None = None
    preserve_terms: list[str] = Field(default_factory=list)

    @field_validator("target_language")
    @classmethod
    def _clean_target(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("target_language must be at least 2 characters.")
        return cleaned

    @field_validator("source_language")
    @classmethod
    def _clean_source(cls, value: str) -> str:
        return value.strip() or "auto"

    @field_validator("preserve_terms", mode="before")
    @classmethod
    def _normalize_terms(cls, value: object) -> list[str]:
        if not value:
            return []
        if isinstance(value, str):
            return [t.strip() for t in value.split(",") if t.strip()]
        if isinstance(value, list):
            return [str(t).strip() for t in value if str(t).strip()]
        return []


class LinkTranslateRequest(BaseModel):
    """Request body for translating an Instagram link or ordered image URLs."""

    url: str | None = Field(default=None, description="Public Instagram post/carousel URL or Graph media ID.")
    image_urls: list[str] = Field(default_factory=list, description="Ordered direct slide image URLs.")
    target_languages: list[str] = Field(..., min_length=1)
    source_language: str = "auto"
    brand_handle: str | None = None
    preserve_terms: list[str] = Field(default_factory=list)


class SlideResult(BaseModel):
    """Output metadata for a single translated slide."""

    index: int
    original_lines: list[str]
    translated_lines: list[str]
    matched_fonts: list[str]
    image_filename: str
    image_url: str


class LineVerification(BaseModel):
    """Cross-engine verification result for a single translated text region."""

    original_text: str
    primary_text: str
    secondary_text: str
    back_translated_text: str | None = None
    secondary_engine: str
    cross_similarity: float
    back_similarity: float
    score: float
    missing_terms: list[str] = Field(default_factory=list)
    passed: bool
    warnings: list[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    """Deck-level verification summary comparing primary translation against a second engine."""

    target_language: str
    secondary_engine: str
    threshold: float = 0.55
    average_score: float
    passed: bool
    lines: list[LineVerification] = Field(default_factory=list)


class VerifyRequest(BaseModel):
    """Request body for POST /api/verify."""

    original_text: str = Field(..., min_length=1)
    translated_text: str = Field(..., min_length=1)
    target_language: str = Field(..., min_length=2)
    source_language: str = "en"
    preserve_terms: list[str] = Field(default_factory=list)
    checker: Literal["auto", "argos", "mint"] = "auto"
    threshold: float = Field(default=0.55, ge=0.0, le=1.0)


class JobResult(BaseModel):
    """Single-language translation output."""

    job_id: str
    source_language: str
    target_language: str
    translator_used: str
    slide_count: int
    slides: list[SlideResult]
    zip_download_url: str
    verification: VerificationResult | None = None


class BatchResult(BaseModel):
    """Multi-language translation output (extract once, translate to many)."""

    batch_id: str
    source_language: str
    target_languages: list[str]
    translator_used: str
    slide_count: int
    results: list[JobResult]
    batch_zip_download_url: str
