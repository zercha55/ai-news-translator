"""Programmatic visual font recognition using pixel IoU, aspect ratio, and ink weight matching."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Ordered catalog of common social-media & editorial fonts (sans, condensed, geometric, serif)
CANDIDATE_FONT_PATHS: tuple[str, ...] = (
    # Inter (modern grotesque — very common on Instagram / Canva / Figma)
    "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
    "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
    "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Black.otf",
    # Liberation Sans (metric-identical to Helvetica / Arial)
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    # Montserrat (geometric display — very popular on Instagram carousels)
    "/usr/share/fonts/truetype/montserrat/Montserrat-Regular.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Medium.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-SemiBold.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-ExtraBold.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Black.ttf",
    # Roboto & Roboto Condensed
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Medium.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Black.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Regular.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Medium.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Bold.ttf",
    # Serif options (editorial news pages)
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    # DejaVu fallback
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

CJK_BOLD_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
CJK_REGULAR_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


@dataclass(frozen=True)
class FontMatch:
    """Best visually matched installed font + measured typography metrics."""

    font_path: str
    font_name: str
    score: float
    tracking_ratio: float  # >0 adds spacing, <0 tightens spacing relative to font_size
    is_bold: bool


@lru_cache(maxsize=1)
def available_candidate_fonts() -> tuple[str, ...]:
    """Return existing installed font paths from the candidate catalog."""
    return tuple(p for p in CANDIDATE_FONT_PATHS if Path(p).is_file())


@lru_cache(maxsize=256)
def _cached_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=max(8, size))


def calibrate_font_size(font_path: str, target_cap_height: int, sample_text: str = "H") -> int:
    """Find the exact TrueType font size whose rendered glyph height matches target_cap_height."""
    target = max(8, target_cap_height)
    probe_size = 100
    font = _cached_font(font_path, probe_size)
    bbox = font.getbbox(sample_text)
    rendered_h = max(1, bbox[3] - bbox[1])
    estimated = max(8, int(round(probe_size * (target / rendered_h))))

    # Fine-tune within ±2px for exact pixel cap-height match
    best_size = estimated
    best_err = 9999
    for cand in range(max(8, estimated - 2), estimated + 3):
        c_bbox = _cached_font(font_path, cand).getbbox(sample_text)
        err = abs((c_bbox[3] - c_bbox[1]) - target)
        if err < best_err:
            best_err = err
            best_size = cand
    return best_size


def match_region_font(
    image: Image.Image,
    word_samples: list[tuple[tuple[int, int, int, int], str]],
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
) -> FontMatch:
    """Programmatically identify the closest installed font by visual glyph comparison.

    Extracts binarized foreground glyph masks from up to 4 clean word crops on the
    original slide and compares them against every candidate font via:
    1. Pixel Intersection-over-Union (IoU) on normalized word bitmaps
    2. Word aspect-ratio similarity (width / height)
    3. Stroke ink-fill density (accurately distinguishes Regular vs SemiBold vs Bold vs Black)
    """
    candidates = available_candidate_fonts()
    if not candidates or not word_samples:
        fallback = candidates[0] if candidates else "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        return FontMatch(
            font_path=fallback,
            font_name=Path(fallback).stem,
            score=0.0,
            tracking_ratio=0.0,
            is_bold="bold" in Path(fallback).stem.lower() or "black" in Path(fallback).stem.lower(),
        )

    # Pick up to 4 clean alphanumeric words (prefer 4–10 chars for rich glyph shapes)
    usable = [
        (box, text)
        for box, text in word_samples
        if len(text) >= 3 and any(ch.isalpha() for ch in text) and (box[2] - box[0]) >= 16 and (box[3] - box[1]) >= 10
    ]
    usable.sort(key=lambda item: (min(len(item[1]), 9), item[0][2] - item[0][0]), reverse=True)
    selected = usable[:4] if usable else word_samples[:2]

    extracted_masks: list[tuple[str, Image.Image, float, float, int, int]] = []
    for box, text in selected:
        mask = _extract_word_mask(image, box, bg_rgb, fg_rgb)
        if mask is None:
            continue
        mw, mh = mask.size
        if mw < 8 or mh < 8:
            continue
        aspect = mw / max(1.0, float(mh))
        ink = _mask_ink_density(mask)
        extracted_masks.append((text, mask, aspect, ink, mw, mh))

    if not extracted_masks:
        fallback = candidates[0]
        return FontMatch(
            font_path=fallback,
            font_name=Path(fallback).stem,
            score=0.0,
            tracking_ratio=0.0,
            is_bold="bold" in Path(fallback).stem.lower(),
        )

    best_path = candidates[0]
    best_score = -1.0
    best_tracking = 0.0

    for font_path in candidates:
        word_scores: list[float] = []
        tracking_estimates: list[float] = []

        for text, orig_mask, orig_aspect, orig_ink, orig_w, orig_h in extracted_masks:
            cand_mask, pt_size = _render_word_mask(font_path, text, target_h=orig_h)
            if cand_mask is None:
                continue
            cw, ch = cand_mask.size
            cand_aspect = cw / max(1.0, float(ch))
            cand_ink = _mask_ink_density(cand_mask)

            # Resize both to a common small grid for fast, crisp pixel IoU comparison
            norm_h = 32
            norm_w = max(16, min(220, int(round(norm_h * orig_aspect))))
            a = orig_mask.resize((norm_w, norm_h), Image.Resampling.BILINEAR)
            b = cand_mask.resize((norm_w, norm_h), Image.Resampling.BILINEAR)
            iou = _binary_iou(a, b)

            aspect_err = abs(cand_aspect - orig_aspect) / max(0.25, orig_aspect)
            ink_err = abs(cand_ink - orig_ink)

            # Weighted visual similarity: IoU captures letterform shape, aspect & ink capture width/weight
            score = (iou * 0.62) + (max(0.0, 1.0 - aspect_err * 2.2) * 0.23) + (max(0.0, 1.0 - ink_err * 3.0) * 0.15)
            word_scores.append(score)

            if len(text) >= 2 and pt_size > 0:
                delta_per_gap = (orig_w - cw) / max(1, len(text) - 1)
                tracking_estimates.append(delta_per_gap / pt_size)

        if not word_scores:
            continue
        avg_score = statistics.mean(word_scores)
        if avg_score > best_score:
            best_score = avg_score
            best_path = font_path
            if tracking_estimates:
                med_track = statistics.median(tracking_estimates)
                # Clamp extreme OCR-jitter tracking so glyphs never collide or drift apart
                best_tracking = max(-0.08, min(0.12, med_track))

    stem = Path(best_path).stem
    lower_stem = stem.lower()
    is_bold = any(tag in lower_stem for tag in ("semibold", "bold", "extrabold", "black"))
    return FontMatch(
        font_path=best_path,
        font_name=stem,
        score=round(best_score, 4),
        tracking_ratio=round(best_tracking, 4),
        is_bold=is_bold,
    )


def _extract_word_mask(
    image: Image.Image,
    box: tuple[int, int, int, int],
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
) -> Image.Image | None:
    """Binarize a word crop from the original slide into a tightly cropped L-mode glyph mask."""
    img_w, img_h = image.size
    x0 = max(0, box[0] - 2)
    y0 = max(0, box[1] - 2)
    x1 = min(img_w, box[2] + 2)
    y1 = min(img_h, box[3] + 2)
    if x1 <= x0 or y1 <= y0:
        return None

    crop = image.crop((x0, y0, x1, y1)).convert("RGB")
    w, h = crop.size
    src = crop.load()
    mask = Image.new("L", (w, h), 0)
    dst = mask.load()

    bg_fg_dist = max(
        60.0,
        float(abs(fg_rgb[0] - bg_rgb[0]) + abs(fg_rgb[1] - bg_rgb[1]) + abs(fg_rgb[2] - bg_rgb[2])),
    )
    threshold = bg_fg_dist * 0.45

    for y in range(h):
        for x in range(w):
            r, g, b = src[x, y]
            dist_bg = abs(r - bg_rgb[0]) + abs(g - bg_rgb[1]) + abs(b - bg_rgb[2])
            if dist_bg >= threshold:
                dst[x, y] = 255

    tight = mask.getbbox()
    return mask.crop(tight) if tight else None


def _render_word_mask(font_path: str, text: str, target_h: int) -> tuple[Image.Image | None, int]:
    """Render candidate word tightly cropped to its exact ink pixels."""
    pt_size = calibrate_font_size(font_path, target_cap_height=max(14, target_h), sample_text=text)
    font = _cached_font(font_path, pt_size)
    bbox = font.getbbox(text)
    w = max(4, bbox[2] - bbox[0] + 8)
    h = max(4, bbox[3] - bbox[1] + 8)

    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    draw.text((4 - bbox[0], 4 - bbox[1]), text, font=font, fill=255)

    tight = img.getbbox()
    return (img.crop(tight), pt_size) if tight else (None, pt_size)


def _mask_ink_density(mask: Image.Image) -> float:
    hist = mask.histogram()
    total = max(1, mask.size[0] * mask.size[1])
    ink = sum(hist[128:])
    return ink / total


def _binary_iou(a: Image.Image, b: Image.Image) -> float:
    pa = a.tobytes()
    pb = b.tobytes()
    inter = 0
    union = 0
    for va, vb in zip(pa, pb):
        fa = va >= 110
        fb = vb >= 110
        if fa and fb:
            inter += 1
            union += 1
        elif fa or fb:
            union += 1
    return inter / union if union > 0 else 0.0
