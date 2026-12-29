"""Fast NumPy-vectorized visual font recognizer (family, weight, cap height, tracking)."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CANDIDATE_FONT_PATHS: tuple[str, ...] = (
    "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
    "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
    "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "/usr/share/fonts/opentype/inter/Inter-ExtraBold.otf",
    "/usr/share/fonts/opentype/inter/Inter-Black.otf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Regular.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Medium.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-SemiBold.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-ExtraBold.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Black.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Medium.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Black.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Regular.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoCondensed-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

CJK_BOLD_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
CJK_REGULAR_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
NORM_H = 28


@dataclass(frozen=True)
class FontMatch:
    font_path: str
    font_name: str
    score: float
    tracking_ratio: float
    is_bold: bool


@lru_cache(maxsize=1)
def available_fonts() -> tuple[str, ...]:
    return tuple(p for p in CANDIDATE_FONT_PATHS if Path(p).is_file())


@lru_cache(maxsize=512)
def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=max(8, size))


@lru_cache(maxsize=512)
def calibrate_font_size(font_path: str, target_cap_height: int, sample_text: str = "H") -> int:
    """Return the TrueType size whose rendered glyph height matches target_cap_height."""
    target = max(8, target_cap_height)
    probe = load_font(font_path, 100).getbbox(sample_text)
    est = max(8, int(round(100 * target / max(1, probe[3] - probe[1]))))
    best_size, best_err = est, 9999
    for cand in range(max(8, est - 2), est + 3):
        b = load_font(font_path, cand).getbbox(sample_text)
        err = abs((b[3] - b[1]) - target)
        if err < best_err:
            best_err, best_size = err, cand
    return best_size


def match_region_font(
    image: Image.Image,
    word_samples: list[tuple[tuple[int, int, int, int], str]],
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
) -> FontMatch:
    """Recognize the closest installed font using vectorized NumPy glyph IoU + aspect + weight."""
    candidates = available_fonts()
    if not candidates or not word_samples:
        fallback = candidates[0] if candidates else "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        stem = Path(fallback).stem
        return FontMatch(fallback, stem, 0.0, 0.0, "bold" in stem.lower() or "black" in stem.lower())

    usable = [
        (box, text)
        for box, text in word_samples
        if len(text) >= 3 and any(c.isalpha() for c in text) and (box[2] - box[0]) >= 16 and (box[3] - box[1]) >= 10
    ]
    usable.sort(key=lambda item: (min(len(item[1]), 9), item[0][2] - item[0][0]), reverse=True)
    selected = usable[:3] if usable else word_samples[:2]

    orig_samples: list[tuple[str, np.ndarray, float, float, int, int]] = []
    for box, text in selected:
        extracted = _extract_word_mask_np(image, box, bg_rgb, fg_rgb)
        if extracted is not None:
            orig_samples.append((text, *extracted))

    if not orig_samples:
        fallback = candidates[0]
        stem = Path(fallback).stem
        return FontMatch(fallback, stem, 0.0, 0.0, "bold" in stem.lower())

    best_path, best_score, best_track = candidates[0], -1.0, 0.0

    for font_path in candidates:
        scores: list[float] = []
        tracks: list[float] = []
        for text, orig_bool, orig_aspect, orig_ink, orig_w, orig_h in orig_samples:
            norm_h, norm_w = orig_bool.shape
            rendered = _render_word_mask_np(font_path, text, orig_h, norm_w, norm_h)
            if rendered is None:
                continue
            cand_bool, cand_aspect, cand_ink, cand_w, pt_size = rendered

            inter = int(np.count_nonzero(orig_bool & cand_bool))
            union = int(np.count_nonzero(orig_bool | cand_bool))
            iou = inter / union if union else 0.0

            aspect_err = abs(cand_aspect - orig_aspect) / max(0.25, orig_aspect)
            ink_err = abs(cand_ink - orig_ink)
            score = (iou * 0.62) + (max(0.0, 1.0 - aspect_err * 2.2) * 0.23) + (max(0.0, 1.0 - ink_err * 3.0) * 0.15)
            scores.append(score)

            if len(text) >= 2 and pt_size > 0:
                tracks.append(((orig_w - cand_w) / (len(text) - 1)) / pt_size)

        if scores:
            avg = statistics.mean(scores)
            if avg > best_score:
                best_score = avg
                best_path = font_path
                if tracks:
                    best_track = max(-0.08, min(0.12, statistics.median(tracks)))

    stem = Path(best_path).stem
    lower = stem.lower()
    is_bold = any(tag in lower for tag in ("semibold", "bold", "extrabold", "black"))
    return FontMatch(best_path, stem, round(best_score, 4), round(best_track, 4), is_bold)


def _extract_word_mask_np(
    image: Image.Image,
    box: tuple[int, int, int, int],
    bg_rgb: tuple[int, int, int],
    fg_rgb: tuple[int, int, int],
) -> tuple[np.ndarray, float, float, int, int] | None:
    w_img, h_img = image.size
    x0, y0 = max(0, box[0] - 2), max(0, box[1] - 2)
    x1, y1 = min(w_img, box[2] + 2), min(h_img, box[3] + 2)
    if x1 <= x0 or y1 <= y0:
        return None

    arr = np.asarray(image.crop((x0, y0, x1, y1)).convert("RGB"), dtype=np.int16)
    bg = np.array(bg_rgb, dtype=np.int16)
    fg = np.array(fg_rgb, dtype=np.int16)
    threshold = max(60.0, float(np.abs(fg - bg).sum())) * 0.45

    mask = np.abs(arr - bg).sum(axis=2) >= threshold
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None

    tight = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    mh, mw = tight.shape
    if mw < 8 or mh < 8:
        return None

    aspect = mw / float(mh)
    ink = float(tight.mean())
    norm_w = max(16, min(200, int(round(NORM_H * aspect))))
    resized = Image.fromarray((tight.astype(np.uint8) * 255), mode="L").resize(
        (norm_w, NORM_H), Image.Resampling.BILINEAR
    )
    return (np.asarray(resized) >= 110), aspect, ink, mw, mh


@lru_cache(maxsize=2048)
def _render_word_mask_np(
    font_path: str,
    text: str,
    target_h: int,
    norm_w: int,
    norm_h: int,
) -> tuple[np.ndarray, float, float, int, int] | None:
    pt = calibrate_font_size(font_path, max(14, target_h), sample_text=text)
    font = load_font(font_path, pt)
    bbox = font.getbbox(text)
    w, h = max(4, bbox[2] - bbox[0] + 6), max(4, bbox[3] - bbox[1] + 6)

    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).text((3 - bbox[0], 3 - bbox[1]), text, font=font, fill=255)
    tight = img.getbbox()
    if not tight:
        return None

    cropped = img.crop(tight)
    cw, ch = cropped.size
    arr = np.asarray(cropped)
    ink = float((arr >= 128).mean())
    resized = cropped.resize((norm_w, norm_h), Image.Resampling.BILINEAR)
    return (np.asarray(resized) >= 110), (cw / max(1.0, float(ch))), ink, cw, pt
