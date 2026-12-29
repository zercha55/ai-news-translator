"""Fast NumPy/C-level in-place slide image renderer preserving original graphics and fonts."""

from __future__ import annotations

import io
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ai_news_translator.font_matcher import (
    CJK_BOLD_FONT,
    CJK_REGULAR_FONT,
    calibrate_font_size,
    load_font,
    match_region_font,
)
from ai_news_translator.models import SlideRegions, TextRegion, TranslateOptions
from ai_news_translator.translator import resolve_folder_code

CJK_RE = re.compile(r"[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
ARABIC_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")

ARABIC_BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
ARABIC_REGULAR_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DEVANAGARI_BOLD_FONT = "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"
DEVANAGARI_REGULAR_FONT = "/usr/share/fonts/truetype/freefont/FreeSans.ttf"


def _select_script_font(text: str, lang_code: str, matched_path: str, is_bold: bool) -> tuple[str, bool, bool]:
    """Return (font_path, is_complex_script, is_rtl) so every script renders cleanly without tofu boxes."""
    if ARABIC_RE.search(text) or lang_code == "ar":
        cand = ARABIC_BOLD_FONT if is_bold else ARABIC_REGULAR_FONT
        return (cand if Path(cand).is_file() else matched_path), True, True
    if DEVANAGARI_RE.search(text) or lang_code == "hi":
        cand = DEVANAGARI_BOLD_FONT if is_bold else DEVANAGARI_REGULAR_FONT
        return (cand if Path(cand).is_file() else matched_path), True, False
    if CJK_RE.search(text) or lang_code in {"ja", "ko", "zh"}:
        cand = CJK_BOLD_FONT if is_bold else CJK_REGULAR_FONT
        return (cand if Path(cand).is_file() else matched_path), True, False
    return matched_path, False, False


def render_deck_parallel(
    source_images: list[bytes],
    translated_slides: list[SlideRegions],
    options: TranslateOptions,
) -> tuple[list[tuple[str, bytes]], bytes]:
    """Render all translated slides in parallel and package them into slides.zip."""
    if len(source_images) == 1:
        rendered = [("slide_01.png", render_slide_in_place(source_images[0], translated_slides[0], options))]
    else:
        workers = min(len(source_images), max(2, os.cpu_count() or 2))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(render_slide_in_place, img, slide, options)
                for img, slide in zip(source_images, translated_slides)
            ]
            rendered = [
                (f"slide_{slide.index:02d}.png", f.result())
                for slide, f in zip(translated_slides, futures)
            ]

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, png in rendered:
            zf.writestr(name, png)
    return rendered, buf.getvalue()


def render_slide_in_place(
    source_image_bytes: bytes,
    slide: SlideRegions,
    options: TranslateOptions,
) -> bytes:
    """Replace detected text regions right on top of the original image."""
    with Image.open(io.BytesIO(source_image_bytes)) as src:
        original = src.convert("RGB")

    img_w, img_h = original.size
    orig_arr = np.asarray(original, dtype=np.int16)
    canvas = original.copy()

    if not slide.regions:
        out = io.BytesIO()
        canvas.save(out, format="PNG")
        return out.getvalue()

    lang_code = resolve_folder_code(options.target_language)
    regions_sorted = sorted(slide.regions, key=lambda r: (r.bbox[1], r.bbox[0]))

    # 1. Sample colors, visually match fonts, and erase old text cleanly
    styles = []
    for reg in regions_sorted:
        bg_rgb = _sample_bg_np(orig_arr, reg.bbox)
        fg_rgb = _sample_fg_np(orig_arr, reg.bbox, bg_rgb)
        font_match = match_region_font(original, reg.word_samples, bg_rgb, fg_rgb)
        reg.matched_font = font_match.font_name
        styles.append((reg, fg_rgb, font_match))
        _erase_region_fast(canvas, reg.bbox, reg.font_height)

    # 2. Draw translated text using the matched font, exact cap-height, tracking, and line step
    draw = ImageDraw.Draw(canvas)
    margin_x = max(24, int(img_w * 0.035))

    for idx, (reg, fg_rgb, font_match) in enumerate(styles):
        text = reg.text.strip()
        if not text:
            continue

        x0, y0, x1, y1 = reg.bbox
        box_w, box_h = max(40, x1 - x0), max(20, y1 - y0)
        next_y0 = regions_sorted[idx + 1].bbox[1] - 10 if idx + 1 < len(regions_sorted) else img_h - 14
        max_h = max(box_h, min(int(box_h * 1.15), max(box_h, next_y0 - y0)))

        if reg.align == "center":
            if box_w >= img_w * 0.45:
                draw_x0, draw_w = margin_x, img_w - margin_x * 2
            else:
                exp_w = min(img_w - margin_x * 2, max(box_w + reg.font_height * 6, int(box_w * 1.6)))
                cx = (x0 + x1) // 2
                draw_x0 = max(margin_x, min(img_w - margin_x - exp_w, cx - exp_w // 2))
                draw_w = exp_w
        else:
            draw_x0 = max(margin_x, x0)
            draw_w = max(box_w, img_w - margin_x - draw_x0)

        font_path, is_complex, is_rtl = _select_script_font(text, lang_code, font_match.font_path, font_match.is_bold)
        _draw_fitted_text(
            draw=draw,
            text=text,
            x0=draw_x0,
            y0=y0,
            box_w=draw_w,
            box_h=box_h,
            max_h=max_h,
            orig_font_h=reg.font_height,
            orig_line_step=reg.line_step,
            font_path=font_path,
            tracking_ratio=0.0 if is_complex else font_match.tracking_ratio,
            align=reg.align,
            color=fg_rgb,
            is_rtl=is_rtl,
        )

    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


def _sample_bg_np(arr: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[int, int, int]:
    h, w, _ = arr.shape
    x0, y0, x1, y1 = bbox
    top = arr[max(0, y0 - 8), max(0, x0 - 6) : min(w, x1 + 6)]
    bot = arr[min(h - 1, y1 + 8), max(0, x0 - 6) : min(w, x1 + 6)]
    left = arr[max(0, y0) : min(h, y1), max(0, x0 - 8)]
    right = arr[max(0, y0) : min(h, y1), min(w - 1, x1 + 8)]
    border = np.concatenate([top, bot, left, right], axis=0)
    if border.size == 0:
        return (0, 0, 0)
    med = np.median(border, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _sample_fg_np(
    arr: np.ndarray,
    bbox: tuple[int, int, int, int],
    bg_rgb: tuple[int, int, int],
) -> tuple[int, int, int]:
    h, w, _ = arr.shape
    x0, y0 = max(0, bbox[0]), max(0, bbox[1])
    x1, y1 = min(w, bbox[2]), min(h, bbox[3])
    crop = arr[y0:y1:2, x0:x1:2]
    if crop.size == 0:
        return (255, 255, 255)

    bg = np.array(bg_rgb, dtype=np.int16)
    flat = crop.reshape(-1, 3)
    dists = np.abs(flat - bg).sum(axis=1)
    k = max(1, flat.shape[0] // 8)
    top_idx = np.argpartition(dists, -k)[-k:]
    med = np.median(flat[top_idx], axis=0)
    fg = (int(med[0]), int(med[1]), int(med[2]))

    if abs(fg[0] - bg_rgb[0]) + abs(fg[1] - bg_rgb[1]) + abs(fg[2] - bg_rgb[2]) < 180:
        luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        return (255, 255, 255) if luma < 128 else (15, 23, 42)
    return fg


def _erase_region_fast(canvas: Image.Image, bbox: tuple[int, int, int, int], font_h: int) -> None:
    """Erase bbox in ~2ms via NumPy border strips + C-level bilinear vertical gradient."""
    img_w, img_h = canvas.size
    pad = max(6, int(font_h * 0.16))
    feather = max(4, min(14, font_h // 4))

    ex0 = max(0, bbox[0] - pad - feather)
    ey0 = max(0, bbox[1] - pad - feather)
    ex1 = min(img_w, bbox[2] + pad + feather)
    ey1 = min(img_h, bbox[3] + pad + feather)
    pw, ph = max(1, ex1 - ex0), max(1, ey1 - ey0)

    canvas_arr = np.asarray(canvas, dtype=np.int16)
    t_slice = canvas_arr[max(0, ey0 - 4) : max(1, ey0), ex0:ex1]
    b_slice = canvas_arr[min(img_h - 1, ey1) : min(img_h, ey1 + 4), ex0:ex1]
    top_strip = np.median(t_slice, axis=0)
    bot_strip = np.median(b_slice, axis=0)

    # Clamp outlier spikes (e.g. thin divider lines) so they never streak vertically
    for strip in (top_strip, bot_strip):
        med = np.median(strip, axis=0)
        outliers = np.abs(strip - med).sum(axis=1) > 90
        strip[outliers] = med

    # Stack 1px top strip + 1px bottom strip and stretch vertically in C
    two_row = np.stack([top_strip, bot_strip], axis=0).clip(0, 255).astype(np.uint8)
    patch = Image.fromarray(two_row, mode="RGB").resize((pw, ph), Image.Resampling.BILINEAR)

    mask = Image.new("L", (pw, ph), 0)
    md = ImageDraw.Draw(mask)
    md.rectangle(
        [(max(0, bbox[0] - pad - ex0), max(0, bbox[1] - pad - ey0)), (min(pw, bbox[2] + pad - ex0), min(ph, bbox[3] + pad - ey0))],
        fill=255,
    )
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(2, feather // 2)))
    ImageDraw.Draw(mask).rectangle(
        [(max(0, bbox[0] - 2 - ex0), max(0, bbox[1] - 2 - ey0)), (min(pw, bbox[2] + 2 - ex0), min(ph, bbox[3] + 2 - ey0))],
        fill=255,
    )
    canvas.paste(patch, (ex0, ey0), mask)


def _draw_fitted_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x0: int,
    y0: int,
    box_w: int,
    box_h: int,
    max_h: int,
    orig_font_h: int,
    orig_line_step: int | None,
    font_path: str,
    tracking_ratio: float,
    align: str,
    color: tuple[int, int, int],
    is_rtl: bool = False,
) -> None:
    base_pt = calibrate_font_size(font_path, orig_font_h, "H")
    min_pt = max(12, int(base_pt * 0.50))
    step_ratio = max(1.15, min(1.85, (orig_line_step / max(1.0, float(orig_font_h))) if orig_line_step else 1.42))

    chosen = None
    size = base_pt
    while size >= min_pt:
        font = load_font(font_path, size)
        track = tracking_ratio * size
        lines = _wrap_tracked(text, font, box_w, track, is_rtl=is_rtl)
        hb = font.getbbox("H")
        cap_h = max(8, hb[3] - hb[1])
        step = max(cap_h + 4, int(round(cap_h * step_ratio)))
        ink_h = cap_h + (len(lines) - 1) * step
        chosen = (font, lines, step, cap_h, track, hb[1])
        if ink_h <= max_h:
            break
        nxt = int(size * 0.94)
        size = nxt if nxt < size else size - 1

    assert chosen is not None
    font, lines, step, cap_h, track, top_bearing = chosen
    ink_h = cap_h + (len(lines) - 1) * step
    target_h = max(box_h, min(max_h, ink_h))
    cursor_y = y0 + max(0, (target_h - ink_h) // 2)

    for line in lines:
        lw = _tracked_width(line, font, track, is_rtl=is_rtl)
        if align == "center":
            dx = x0 + max(0, (box_w - lw) // 2)
        elif is_rtl:
            dx = x0 + max(0, box_w - lw)
        else:
            dx = x0
        _draw_tracked(draw, dx, cursor_y - top_bearing, line, font, color, track, is_rtl=is_rtl)
        cursor_y += step


def _tracked_width(text: str, font: ImageFont.FreeTypeFont, track: float, is_rtl: bool = False) -> int:
    if not text:
        return 0
    if abs(track) < 0.25 or is_rtl:
        b = font.getbbox(text, direction="rtl" if is_rtl else None)
        return max(0, b[2] - b[0])
    return max(0, int(round(sum(font.getlength(c) for c in text) + track * max(0, len(text) - 1))))


def _draw_tracked(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
    track: float,
    is_rtl: bool = False,
) -> None:
    if abs(track) < 0.25 or is_rtl:
        draw.text((x, y), text, font=font, fill=color, direction="rtl" if is_rtl else None)
        return
    cx = float(x)
    for i, ch in enumerate(text):
        draw.text((int(round(cx)), y), ch, font=font, fill=color)
        cx += font.getlength(ch) + (track if i + 1 < len(text) else 0.0)


def _wrap_tracked(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_w: int,
    track: float,
    is_rtl: bool = False,
) -> list[str]:
    if not text.strip():
        return []
    # Korean uses spaces between words; only Chinese/Japanese lack word spaces
    has_no_space_cjk = bool(re.search(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]", text))
    if has_no_space_cjk:
        # Keep ASCII brand words (e.g. GEMINI, GOOGLE) and attached punctuation whole
        tokens = re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?|\s+|.", text)
        joiner = ""
    else:
        tokens = text.split()
        joiner = " "

    lines: list[str] = []
    cur = ""
    for tok in tokens:
        if has_no_space_cjk and not cur and tok.isspace():
            continue
        cand = f"{cur}{joiner}{tok}" if cur else tok
        if _tracked_width(cand, font, track, is_rtl=is_rtl) <= max_w:
            cur = cand
            continue
        if cur:
            lines.append(cur.rstrip())
            cur = ""
            if has_no_space_cjk and tok.isspace():
                continue
        if _tracked_width(tok, font, track, is_rtl=is_rtl) <= max_w:
            cur = tok
        else:
            chunk = ""
            for ch in tok:
                if chunk and _tracked_width(chunk + ch, font, track, is_rtl=is_rtl) > max_w:
                    lines.append(chunk)
                    chunk = ch
                else:
                    chunk += ch
            cur = chunk
    if cur.strip():
        lines.append(cur.rstrip())
    return lines
