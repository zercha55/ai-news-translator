"""Data models and configuration enums for AI News Translator."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class PlatformPreset(str, Enum):
    """Target social-media aspect ratio presets."""

    INSTAGRAM_PORTRAIT = "instagram_portrait"  # 1080x1350 (4:5)
    SQUARE = "square"  # 1080x1080 (1:1)
    STORY = "story"  # 1080x1920 (9:16)
    LANDSCAPE = "landscape"  # 1920x1080 (16:9)

    @property
    def dimensions(self) -> tuple[int, int]:
        return {
            PlatformPreset.INSTAGRAM_PORTRAIT: (1080, 1350),
            PlatformPreset.SQUARE: (1080, 1080),
            PlatformPreset.STORY: (1080, 1920),
            PlatformPreset.LANDSCAPE: (1920, 1080),
        }[self]


class ThemePreset(str, Enum):
    """Visual styling themes for reformatted social-media slides."""

    DARK_EDITORIAL = "dark_editorial"
    LIGHT_CLEAN = "light_clean"
    BOLD_SIGNAL = "bold_signal"


class TonePreset(str, Enum):
    """Translation tone optimized for different audiences."""

    SOCIAL_NEWS = "social_news"
    FAITHFUL = "faithful"
    CASUAL = "casual"
    PROFESSIONAL = "professional"


class TextRegion(BaseModel):
    """A grouped text block detected on an original slide image with its bounding box."""

    bbox: tuple[int, int, int, int] = Field(
        ...,
        description="Bounding box (x0, y0, x1, y1) in original image pixels.",
    )
    text: str = Field(..., description="Full merged text of this visual region.")
    font_height: int = Field(default=36, ge=8, description="Estimated original line height in px.")
    line_step: int | None = Field(
        default=None,
        description="Measured vertical baseline-to-baseline distance between lines in px.",
    )
    align: Literal["left", "center"] = Field(default="center")
    is_all_caps: bool = Field(default=False)
    is_small_badge: bool = Field(
        default=False,
        description="True for small header logos/watermarks above the main headline.",
    )
    word_samples: list[tuple[tuple[int, int, int, int], str]] = Field(
        default_factory=list,
        exclude=True,
        description="Original OCR word boxes used for programmatic visual font recognition.",
    )
    matched_font: str | None = Field(
        default=None,
        description="Programmatically recognized font name for this region.",
    )


class SlideContent(BaseModel):
    """Structured text extracted from (or translated for) a single slide."""

    index: int = Field(..., ge=1, description="1-based slide number.")
    headline: str = Field(..., min_length=1, description="Primary slide heading.")
    body_lines: list[str] = Field(
        default_factory=list,
        description="Supporting bullet points or paragraphs on the slide.",
    )
    footer_note: str | None = Field(
        default=None,
        description="Optional source attribution or small callout at the bottom.",
    )
    regions: list[TextRegion] = Field(
        default_factory=list,
        description="Optional pixel-level text regions for in-place image translation.",
    )


class TranslationParams(BaseModel):
    """Parameters controlling extraction, translation, and social-media formatting."""

    target_language: str = Field(
        ...,
        min_length=2,
        description="Desired output language name or ISO code (e.g. 'Spanish', 'es', 'ja').",
    )
    source_language: str = Field(
        default="auto",
        description="Input language name/code, or 'auto' to detect automatically.",
    )
    platform: PlatformPreset = Field(
        default=PlatformPreset.INSTAGRAM_PORTRAIT,
        description="Target social-media dimensions.",
    )
    theme: ThemePreset = Field(
        default=ThemePreset.DARK_EDITORIAL,
        description="Visual theme for card-mode slides.",
    )
    tone: TonePreset = Field(
        default=TonePreset.SOCIAL_NEWS,
        description="Translation tone/style.",
    )
    brand_handle: str | None = Field(
        default=None,
        description="Optional social handle (replaces small source badge or appears in footer).",
    )
    preserve_terms: list[str] = Field(
        default_factory=list,
        description="Extra brand names or AI acronyms kept untranslated.",
    )
    output_format: Literal["png_zip", "pptx", "both"] = Field(
        default="png_zip",
        description="Output artifact type (social PNG carousel ZIP, translated PPTX, or both).",
    )
    render_mode: Literal["auto", "in_place", "card"] = Field(
        default="auto",
        description="'auto' edits original slide images in-place when images are uploaded, or renders cards for text/PPTX.",
    )
    translator_provider: Literal["auto", "gemini", "openai", "google_free", "argos", "demo"] = Field(
        default="auto",
        description="Translation provider override ('auto' picks Gemini/OpenAI if set, else free Google Translate + Argos).",
    )

    @field_validator("target_language")
    @classmethod
    def _clean_target_language(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("target_language must be at least 2 characters.")
        return cleaned

    @field_validator("source_language")
    @classmethod
    def _clean_source_language(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned if cleaned else "auto"

    @field_validator("preserve_terms", mode="before")
    @classmethod
    def _normalize_preserve_terms(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [term.strip() for term in value.split(",") if term.strip()]
        if isinstance(value, list):
            return [str(term).strip() for term in value if str(term).strip()]
        return []


class TranslateSlidesRequest(TranslationParams):
    """JSON request body for translating already-structured slides."""

    slides: list[SlideContent] = Field(
        ...,
        min_length=1,
        description="Ordered list of slides to translate and reformat.",
    )


class RenderedSlide(BaseModel):
    """Result for a single processed slide."""

    index: int
    original: SlideContent
    translated: SlideContent
    image_filename: str
    image_url: str


class PipelineResult(BaseModel):
    """Full output metadata returned by the slideshow translation pipeline."""

    job_id: str
    source_language: str
    target_language: str
    translator_used: str
    platform: PlatformPreset
    theme: ThemePreset
    tone: TonePreset
    dimensions: tuple[int, int]
    slide_count: int
    slides: list[RenderedSlide]
    zip_download_url: str
    pptx_download_url: str | None = None


class BatchPipelineResult(BaseModel):
    """Result for translating one extracted slideshow into multiple target languages."""

    batch_id: str
    source_language: str
    target_languages: list[str]
    translator_used: str
    slide_count: int
    results: list[PipelineResult]
    batch_zip_download_url: str


class InstagramTranslateRequest(BaseModel):
    """Request body for fetching slides from Instagram Graph API or direct image URLs."""

    media_id: str | None = Field(
        default=None,
        description="Instagram Graph API media ID (requires INSTAGRAM_ACCESS_TOKEN).",
    )
    image_urls: list[str] = Field(
        default_factory=list,
        description="Ordered direct slide image URLs (slide 1, slide 2, ...).",
    )
    target_languages: list[str] = Field(
        ...,
        min_length=1,
        description="One or more target languages (e.g. ['Spanish', 'French', 'Japanese']).",
    )
    source_language: str = Field(default="auto")
    platform: PlatformPreset = Field(default=PlatformPreset.INSTAGRAM_PORTRAIT)
    theme: ThemePreset = Field(default=ThemePreset.DARK_EDITORIAL)
    tone: TonePreset = Field(default=TonePreset.SOCIAL_NEWS)
    brand_handle: str | None = Field(default=None)
    preserve_terms: list[str] = Field(default_factory=list)
    translator_provider: Literal["auto", "gemini", "openai", "google_free", "argos", "demo"] = Field(default="auto")
