"""Stage 3: Reformat translated slides into social-media carousel PNGs and/or translated PPTX."""

from __future__ import annotations

import io
import re
import statistics
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ai_news_translator.extractor import DRAWINGML_NS, SLIDE_XML_PATTERN
from ai_news_translator.models import (
    PlatformPreset,
    SlideContent,
    TextRegion,
    ThemePreset,
    TranslationParams,
)
from ai_news_translator.translator import resolve_language_code

LATIN_BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
LATIN_REGULAR_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CJK_BOLD_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
CJK_REGULAR_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

CJK_PATTERN = re.compile(r"[\u3000-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")


@dataclass(frozen=True)
class ThemePalette:
    bg_top: tuple[int, int, int]
    bg_bottom: tuple[int, int, int]
    card_bg: tuple[int, int, int]
    card_border: tuple[int, int, int]
    accent: tuple[int, int, int]
    accent_soft: tuple[int, int, int]
    pill_text: tuple[int, int, int]
    headline: tuple[int, int, int]
    body: tuple[int, int, int]
    muted: tuple[int, int, int]
    dot_inactive: tuple[int, int, int]


PALETTES: dict[ThemePreset, ThemePalette] = {
    ThemePreset.DARK_EDITORIAL: ThemePalette(
        bg_top=(11, 17, 32),
        bg_bottom=(23, 37, 64),
        card_bg=(20, 30, 52),
        card_border=(51, 65, 95),
        accent=(56, 189, 248),
        accent_soft=(14, 58, 92),
        pill_text=(186, 230, 253),
        headline=(248, 250, 252),
        body=(226, 232, 240),
        muted=(148, 163, 184),
        dot_inactive=(71, 85, 105),
    ),
    ThemePreset.LIGHT_CLEAN: ThemePalette(
        bg_top=(248, 250, 252),
        bg_bottom=(226, 232, 240),
        card_bg=(255, 255, 255),
        card_border=(203, 213, 225),
        accent=(37, 99, 235),
        accent_soft=(219, 234, 254),
        pill_text=(30, 64, 175),
        headline=(15, 23, 42),
        body=(51, 65, 85),
        muted=(100, 116, 139),
        dot_inactive=(203, 213, 225),
    ),
    ThemePreset.BOLD_SIGNAL: ThemePalette(
        bg_top=(18, 18, 20),
        bg_bottom=(36, 26, 18),
        card_bg=(28, 25, 23),
        card_border=(87, 66, 46),
        accent=(251, 191, 36),
        accent_soft=(69, 43, 12),
        pill_text=(254, 240, 138),
        headline=(255, 251, 235),
        body=(231, 229, 228),
        muted=(168, 162, 158),
        dot_inactive=(87, 83, 78),
    ),
}


def render_slide_png(
    slide: SlideContent,
    total_slides: int,
    params: TranslationParams,
) -> bytes:
    """Render a single translated slide as a crisp, social-media-ready PNG."""
    width, height = params.platform.dimensions
    palette = PALETTES[params.theme]
    lang_tag = resolve_language_code(params.target_language)

    combined_text = " ".join([slide.headline, *slide.body_lines, slide.footer_note or ""])
    use_cjk = bool(CJK_PATTERN.search(combined_text)) or lang_tag in {"JA", "KO", "ZH"}

    image = _create_gradient_background(width, height, palette.bg_top, palette.bg_bottom)
    draw = ImageDraw.Draw(image)

    # Safe padding respects mobile UI overlays (extra vertical margin for 9:16 Stories/Reels)
    pad_x = int(width * 0.08)
    pad_top = int(height * (0.11 if params.platform == PlatformPreset.STORY else 0.075))
    pad_bottom = int(height * (0.11 if params.platform == PlatformPreset.STORY else 0.07))
    content_width = width - (pad_x * 2)

    # Subtle decorative top accent strip
    draw.rectangle([(0, 0), (width, 12)], fill=palette.accent)

    # Top bar: category + language pill on left, slide counter on right
    pill_font = _load_font(max(24, int(width * 0.024)), bold=True, use_cjk=False)
    pill_label = f"AI NEWS  ·  {lang_tag}"
    pill_bbox = draw.textbbox((0, 0), pill_label, font=pill_font)
    pill_w = (pill_bbox[2] - pill_bbox[0]) + 44
    pill_h = (pill_bbox[3] - pill_bbox[1]) + 24
    draw.rounded_rectangle(
        [(pad_x, pad_top), (pad_x + pill_w, pad_top + pill_h)],
        radius=pill_h // 2,
        fill=palette.accent_soft,
        outline=palette.accent,
        width=2,
    )
    draw.text(
        (pad_x + 22, pad_top + 10),
        pill_label,
        font=pill_font,
        fill=palette.pill_text,
    )

    counter_font = _load_font(max(24, int(width * 0.025)), bold=True, use_cjk=False)
    counter_text = f"{slide.index:02d} / {total_slides:02d}"
    counter_bbox = draw.textbbox((0, 0), counter_text, font=counter_font)
    counter_w = counter_bbox[2] - counter_bbox[0]
    draw.text(
        (width - pad_x - counter_w, pad_top + 10),
        counter_text,
        font=counter_font,
        fill=palette.muted,
    )

    # Reserve vertical space for the footer bar + progress dots
    footer_height = 90
    body_top = pad_top + pill_h + int(height * 0.045)
    body_bottom = height - pad_bottom - footer_height
    available_height = max(240, body_bottom - body_top)

    is_cover = slide.index == 1 and len(slide.body_lines) <= 2
    _draw_fitted_slide_content(
        draw=draw,
        slide=slide,
        x=pad_x,
        y=body_top,
        width=content_width,
        max_height=available_height,
        palette=palette,
        use_cjk=use_cjk,
        is_cover=is_cover,
    )

    # Footer separator, optional brand handle, and carousel progress dots
    footer_y = height - pad_bottom - 52
    draw.line([(pad_x, footer_y - 24), (width - pad_x, footer_y - 24)], fill=palette.card_border, width=2)

    handle_font = _load_font(max(24, int(width * 0.024)), bold=False, use_cjk=use_cjk)
    left_footer = params.brand_handle or slide.footer_note or "Swipe for more →"
    if slide.index == total_slides and not params.brand_handle and not slide.footer_note:
        left_footer = f"Translated to {params.target_language}"
    draw.text((pad_x, footer_y), left_footer, font=handle_font, fill=palette.muted)

    _draw_progress_dots(
        draw=draw,
        right_x=width - pad_x,
        center_y=footer_y + 16,
        current_index=slide.index,
        total=total_slides,
        active_color=palette.accent,
        inactive_color=palette.dot_inactive,
    )

    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_in_place_slide_png(
    source_image_bytes: bytes,
    slide: SlideContent,
    params: TranslationParams,
) -> bytes:
    """Replace detected text regions directly on the original slide image cleanly.

    Dynamically samples surrounding background colors (including vertical gradients)
    and foreground text colors for every detected region—no hardcoded layouts.
    """
    with Image.open(io.BytesIO(source_image_bytes)) as src_im:
        original = src_im.convert("RGB")
    img_w, img_h = original.size
    canvas = original.copy()

    if not slide.regions:
        buf = io.BytesIO()
        canvas.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    lang_tag = resolve_language_code(params.target_language)
    regions_sorted = sorted(slide.regions, key=lambda r: (r.bbox[1], r.bbox[0]))

    # Step 1: Sample original text/background colors and seamlessly erase each region
    region_styles: list[tuple[TextRegion, tuple[int, int, int], tuple[int, int, int]]] = []
    for region in regions_sorted:
        bg_rgb = _sample_region_background(original, region.bbox)
        fg_rgb = _sample_region_text_color(original, region.bbox, bg_rgb)
        region_styles.append((region, bg_rgb, fg_rgb))

        # Only erase a small source badge if we're replacing it with a handle or clearing it
        _erase_region_smoothly(canvas, original, region.bbox, region.font_height)

    # Step 2: Draw translated text into each detected region with auto-fit sizing
    draw = ImageDraw.Draw(canvas)
    safe_margin_x = max(24, int(img_w * 0.045))

    for idx, (region, _, fg_rgb) in enumerate(region_styles):
        text = region.text.strip()
        if not text:
            continue

        x0, y0, x1, y1 = region.bbox
        box_w = max(40, x1 - x0)
        box_h = max(20, y1 - y0)

        # Compute non-overlapping vertical headroom up to next region
        next_y0 = regions_sorted[idx + 1].bbox[1] - 12 if idx + 1 < len(regions_sorted) else img_h - 16
        max_h = max(box_h, min(int(box_h * 1.18), max(box_h, next_y0 - y0)))

        # Compute target horizontal bounds preserving centered vs left-aligned layout
        if region.align == "center":
            if box_w >= img_w * 0.45:
                draw_x0 = safe_margin_x
                draw_w = img_w - (safe_margin_x * 2)
            else:
                expanded_w = min(img_w - (safe_margin_x * 2), max(box_w + region.font_height * 4, int(box_w * 1.35)))
                center_x = (x0 + x1) // 2
                draw_x0 = max(safe_margin_x, min(img_w - safe_margin_x - expanded_w, center_x - expanded_w // 2))
                draw_w = expanded_w
        else:
            draw_x0 = max(safe_margin_x, x0)
            draw_w = max(box_w, img_w - safe_margin_x - draw_x0)

        use_cjk = bool(CJK_PATTERN.search(text)) or lang_tag in {"JA", "KO", "ZH"}
        _draw_fitted_region_text(
            draw=draw,
            text=text,
            x0=draw_x0,
            y0=y0,
            box_w=draw_w,
            box_h=box_h,
            max_h=max_h,
            orig_font_h=region.font_height,
            align=region.align,
            color=fg_rgb,
            use_cjk=use_cjk,
        )

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _sample_region_background(image: Image.Image, bbox: tuple[int, int, int, int]) -> tuple[int, int, int]:
    """Estimate background color around a bounding box using perimeter pixel medians."""
    img_w, img_h = image.size
    x0, y0, x1, y1 = bbox
    pixels = image.load()
    samples: list[tuple[int, int, int]] = []

    top_y = max(0, y0 - 8)
    bot_y = min(img_h - 1, y1 + 8)
    step_x = max(1, (x1 - x0) // 24)
    for x in range(max(0, x0 - 6), min(img_w, x1 + 6), step_x):
        samples.append(pixels[x, top_y])
        samples.append(pixels[x, bot_y])

    left_x = max(0, x0 - 8)
    right_x = min(img_w - 1, x1 + 8)
    step_y = max(1, (y1 - y0) // 16)
    for y in range(max(0, y0), min(img_h, y1), step_y):
        samples.append(pixels[left_x, y])
        samples.append(pixels[right_x, y])

    if not samples:
        return (0, 0, 0)
    return (
        int(statistics.median(p[0] for p in samples)),
        int(statistics.median(p[1] for p in samples)),
        int(statistics.median(p[2] for p in samples)),
    )


def _sample_region_text_color(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    bg_rgb: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Detect the dominant foreground text color inside bbox by distance from bg_rgb."""
    img_w, img_h = image.size
    x0, y0, x1, y1 = bbox
    pixels = image.load()
    step_x = max(1, (x1 - x0) // 40)
    step_y = max(1, (y1 - y0) // 24)

    scored: list[tuple[int, tuple[int, int, int]]] = []
    for y in range(max(0, y0), min(img_h, y1), step_y):
        for x in range(max(0, x0), min(img_w, x1), step_x):
            rgb = pixels[x, y]
            dist = abs(rgb[0] - bg_rgb[0]) + abs(rgb[1] - bg_rgb[1]) + abs(rgb[2] - bg_rgb[2])
            scored.append((dist, rgb))

    if not scored:
        return (255, 255, 255)

    scored.sort(key=lambda item: item[0], reverse=True)
    top_count = max(1, len(scored) // 8)
    top_pixels = [rgb for _, rgb in scored[:top_count]]
    fg = (
        int(statistics.median(p[0] for p in top_pixels)),
        int(statistics.median(p[1] for p in top_pixels)),
        int(statistics.median(p[2] for p in top_pixels)),
    )
    # Guarantee clear readability if contrast was noisy
    contrast = abs(fg[0] - bg_rgb[0]) + abs(fg[1] - bg_rgb[1]) + abs(fg[2] - bg_rgb[2])
    if contrast < 180:
        bg_luma = 0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2]
        return (255, 255, 255) if bg_luma < 128 else (15, 23, 42)
    return fg


def _erase_region_smoothly(
    canvas: Image.Image,
    original: Image.Image,
    bbox: tuple[int, int, int, int],
    font_height: int,
) -> None:
    """Erase text in bbox via outlier-resistant per-column gradient interpolation + feathering."""
    img_w, img_h = canvas.size
    core_pad_x = max(6, int(font_height * 0.16))
    core_pad_y = max(6, int(font_height * 0.16))
    feather = max(4, min(14, font_height // 4))

    ex0 = max(0, bbox[0] - core_pad_x - feather)
    ey0 = max(0, bbox[1] - core_pad_y - feather)
    ex1 = min(img_w, bbox[2] + core_pad_x + feather)
    ey1 = min(img_h, bbox[3] + core_pad_y + feather)
    patch_w = max(1, ex1 - ex0)
    patch_h = max(1, ey1 - ey0)

    # Sample from canvas (after prior badges/regions are cleaned) to avoid bleeding neighbor text
    src_px = canvas.load()
    top_y = max(0, ey0 - 1)
    bot_y = min(img_h - 1, ey1 + 1)

    raw_top: list[tuple[int, int, int]] = []
    raw_bot: list[tuple[int, int, int]] = []
    for local_x in range(patch_w):
        gx = ex0 + local_x
        t_samples = [src_px[gx, max(0, top_y - dy)] for dy in range(0, 4)]
        b_samples = [src_px[gx, min(img_h - 1, bot_y + dy)] for dy in range(0, 4)]
        raw_top.append(tuple(int(statistics.median(p[c] for p in t_samples)) for c in range(3)))
        raw_bot.append(tuple(int(statistics.median(p[c] for p in b_samples)) for c in range(3)))

    # Suppress narrow outlier spikes (e.g. thin divider lines or adjacent strokes) so they never streak
    def _clean_strip(strip: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        med = tuple(int(statistics.median(p[c] for p in strip)) for c in range(3))
        cleaned: list[tuple[int, int, int]] = []
        for rgb in strip:
            dist = abs(rgb[0] - med[0]) + abs(rgb[1] - med[1]) + abs(rgb[2] - med[2])
            cleaned.append(med if dist > 90 else rgb)
        return cleaned

    top_strip = _clean_strip(raw_top)
    bot_strip = _clean_strip(raw_bot)

    patch = Image.new("RGB", (patch_w, patch_h))
    patch_px = patch.load()
    denom = max(1, patch_h - 1)
    for local_y in range(patch_h):
        ratio = local_y / denom
        inv = 1.0 - ratio
        for local_x in range(patch_w):
            t_rgb = top_strip[local_x]
            b_rgb = bot_strip[local_x]
            patch_px[local_x, local_y] = (
                int(t_rgb[0] * inv + b_rgb[0] * ratio),
                int(t_rgb[1] * inv + b_rgb[1] * ratio),
                int(t_rgb[2] * inv + b_rgb[2] * ratio),
            )

    # Keep 100% opacity across the entire text bbox + core_pad; feather strictly in the outer border
    mask = Image.new("L", (patch_w, patch_h), 0)
    mask_draw = ImageDraw.Draw(mask)
    inner_x0 = max(0, (bbox[0] - core_pad_x) - ex0)
    inner_y0 = max(0, (bbox[1] - core_pad_y) - ey0)
    inner_x1 = min(patch_w, (bbox[2] + core_pad_x) - ex0)
    inner_y1 = min(patch_h, (bbox[3] + core_pad_y) - ey0)
    mask_draw.rectangle([(inner_x0, inner_y0), (inner_x1, inner_y1)], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(2, feather // 2)))

    # Re-solidify the exact text bbox inside the mask so zero ghost pixels survive
    mask_draw = ImageDraw.Draw(mask)
    core_x0 = max(0, (bbox[0] - 2) - ex0)
    core_y0 = max(0, (bbox[1] - 2) - ey0)
    core_x1 = min(patch_w, (bbox[2] + 2) - ex0)
    core_y1 = min(patch_h, (bbox[3] + 2) - ey0)
    mask_draw.rectangle([(core_x0, core_y0), (core_x1, core_y1)], fill=255)

    canvas.paste(patch, (ex0, ey0), mask)


def _draw_fitted_region_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    x0: int,
    y0: int,
    box_w: int,
    box_h: int,
    max_h: int,
    orig_font_h: int,
    align: str,
    color: tuple[int, int, int],
    use_cjk: bool,
) -> None:
    """Wrap and auto-size translated text to fit naturally inside its original image box."""
    # Start slightly above measured capital height so rendered cap-height matches the original font
    start_size = max(16, int(orig_font_h * 1.18))
    min_size = max(12, int(orig_font_h * 0.45))

    chosen_font = _load_font(start_size, bold=True, use_cjk=use_cjk)
    chosen_lines = [text]
    chosen_line_h = int(start_size * 1.22)

    size = start_size
    while size >= min_size:
        font = _load_font(size, bold=True, use_cjk=use_cjk)
        lines = _wrap_text(draw, text, font, box_w)
        line_h = int(size * 1.24)
        total_h = len(lines) * line_h
        chosen_font, chosen_lines, chosen_line_h = font, lines, line_h
        if total_h <= max_h:
            break
        size = max(min_size - 1, int(size * 0.92) if size > min_size else min_size - 1)

    total_h = len(chosen_lines) * chosen_line_h
    # Vertically center within original box (or grow slightly downward if max_h > box_h)
    target_h = max(box_h, min(max_h, total_h))
    cursor_y = y0 + max(0, (target_h - total_h) // 2)

    for line in chosen_lines:
        line_w = _text_width(draw, line, chosen_font)
        draw_x = x0 + max(0, (box_w - line_w) // 2) if align == "center" else x0
        draw.text((draw_x, cursor_y), line, font=chosen_font, fill=color)
        cursor_y += chosen_line_h


def render_deck_zip(
    slides: list[SlideContent],
    params: TranslationParams,
    source_images: list[bytes] | None = None,
) -> tuple[list[tuple[str, bytes]], bytes]:
    """Render all slides to PNGs (in-place on original images or editorial cards) and bundle ZIP."""
    rendered: list[tuple[str, bytes]] = []
    total = len(slides)
    use_in_place = (
        source_images is not None
        and len(source_images) == len(slides)
        and params.render_mode in {"auto", "in_place"}
    )

    for idx, slide in enumerate(slides):
        filename = f"slide_{slide.index:02d}.png"
        if use_in_place and slide.regions:
            png_bytes = render_in_place_slide_png(source_images[idx], slide, params)
        else:
            png_bytes = render_slide_png(slide, total, params)
        rendered.append((filename, png_bytes))

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for filename, png_bytes in rendered:
            zf.writestr(filename, png_bytes)
    return rendered, zip_buf.getvalue()


def reformat_pptx_bytes(original_pptx: bytes, translated_slides: list[SlideContent]) -> bytes:
    """Produce a translated .pptx by replacing paragraph text inside each slide XML."""
    slide_by_index = {slide.index: slide for slide in translated_slides}
    out_buf = io.BytesIO()

    with zipfile.ZipFile(io.BytesIO(original_pptx), "r") as zin:
        slide_entries: list[tuple[int, str]] = []
        for name in zin.namelist():
            match = SLIDE_XML_PATTERN.match(name)
            if match:
                slide_entries.append((int(match.group(1)), name))
        slide_entries.sort(key=lambda item: item[0])
        entry_to_order = {entry_name: idx for idx, (_, entry_name) in enumerate(slide_entries, start=1)}

        with zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                raw = zin.read(item.filename)
                order_idx = entry_to_order.get(item.filename)
                if order_idx is not None and order_idx in slide_by_index:
                    raw = _replace_slide_xml_text(raw, slide_by_index[order_idx])
                zout.writestr(item, raw)

    return out_buf.getvalue()


def _replace_slide_xml_text(xml_bytes: bytes, slide: SlideContent) -> bytes:
    ET.register_namespace("a", DRAWINGML_NS["a"])
    ET.register_namespace("p", "http://schemas.openxmlformats.org/presentationml/2006/main")
    ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")

    root = ET.fromstring(xml_bytes)
    new_lines = [slide.headline, *slide.body_lines]
    non_empty_paragraphs = []
    for paragraph in root.findall(".//a:p", DRAWINGML_NS):
        text_nodes = paragraph.findall(".//a:t", DRAWINGML_NS)
        combined = "".join(node.text or "" for node in text_nodes).strip()
        if combined and text_nodes:
            non_empty_paragraphs.append(text_nodes)

    for idx, text_nodes in enumerate(non_empty_paragraphs):
        if idx < len(new_lines):
            text_nodes[0].text = new_lines[idx]
            for extra in text_nodes[1:]:
                extra.text = ""
        elif idx == len(new_lines) and len(new_lines) < len(non_empty_paragraphs):
            for node in text_nodes:
                node.text = ""

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _draw_fitted_slide_content(
    draw: ImageDraw.ImageDraw,
    slide: SlideContent,
    x: int,
    y: int,
    width: int,
    max_height: int,
    palette: ThemePalette,
    use_cjk: bool,
    is_cover: bool,
) -> None:
    """Auto-scale headline and body typography so translated text never overflows the card."""
    base_headline_size = 78 if is_cover else 60
    base_body_size = 40 if is_cover else 36

    scale = 1.0
    layout = None
    while scale >= 0.45:
        h_size = max(28, int(base_headline_size * scale))
        b_size = max(20, int(base_body_size * scale))
        h_font = _load_font(h_size, bold=True, use_cjk=use_cjk)
        b_font = _load_font(b_size, bold=False, use_cjk=use_cjk)

        headline_lines = _wrap_text(draw, slide.headline, h_font, width)
        h_line_h = int(h_size * 1.24)
        headline_h = len(headline_lines) * h_line_h

        divider_gap = int(34 * scale) + 6 + int(34 * scale)
        bullet_indent = 38
        body_wrap_w = max(200, width - bullet_indent - 32)
        b_line_h = int(b_size * 1.38)
        item_gap = max(14, int(24 * scale))

        wrapped_items = [_wrap_text(draw, item, b_font, body_wrap_w) for item in slide.body_lines]
        body_h = 0
        if wrapped_items:
            for item_lines in wrapped_items:
                body_h += len(item_lines) * b_line_h + 28
            body_h += item_gap * max(0, len(wrapped_items) - 1)

        total_h = headline_h + (divider_gap + body_h if wrapped_items else 0)
        layout = (h_font, b_font, headline_lines, h_line_h, wrapped_items, b_line_h, item_gap, divider_gap, total_h)
        if total_h <= max_height:
            break
        scale -= 0.08

    assert layout is not None
    h_font, b_font, headline_lines, h_line_h, wrapped_items, b_line_h, item_gap, _, total_h = layout

    # Vertically center cover slides for a balanced editorial look
    cursor_y = y + max(0, (max_height - total_h) // 2) if is_cover else y

    for line in headline_lines:
        draw.text((x, cursor_y), line, font=h_font, fill=palette.headline)
        cursor_y += h_line_h

    if wrapped_items:
        cursor_y += 20
        draw.rounded_rectangle([(x, cursor_y), (x + 110, cursor_y + 7)], radius=4, fill=palette.accent)
        cursor_y += 38

        for item_lines in wrapped_items:
            card_h = len(item_lines) * b_line_h + 28
            if cursor_y + card_h > y + max_height + 16:
                break
            draw.rounded_rectangle(
                [(x, cursor_y), (x + width, cursor_y + card_h)],
                radius=18,
                fill=palette.card_bg,
                outline=palette.card_border,
                width=2,
            )
            # Accent bullet dot
            dot_y = cursor_y + 14 + (b_line_h // 2)
            draw.ellipse([(x + 20, dot_y - 6), (x + 32, dot_y + 6)], fill=palette.accent)

            text_y = cursor_y + 14
            for line in item_lines:
                draw.text((x + 48, text_y), line, font=b_font, fill=palette.body)
                text_y += b_line_h
            cursor_y += card_h + item_gap


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    """Word-wrap text with automatic character-level wrapping for CJK or long tokens."""
    if not text.strip():
        return []

    has_cjk = bool(CJK_PATTERN.search(text))
    tokens = list(text) if has_cjk else text.split()
    joiner = "" if has_cjk else " "

    lines: list[str] = []
    current = ""
    for token in tokens:
        candidate = f"{current}{joiner}{token}" if current else token
        if _text_width(draw, candidate, font) <= max_width:
            current = candidate
            continue

        if current:
            lines.append(current)
            current = ""

        # Handle single token wider than max_width
        if _text_width(draw, token, font) <= max_width:
            current = token
        else:
            chunk = ""
            for ch in token:
                if chunk and _text_width(draw, chunk + ch, font) > max_width:
                    lines.append(chunk)
                    chunk = ch
                else:
                    chunk += ch
            current = chunk

    if current:
        lines.append(current)
    return lines


def _text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0])


def _draw_progress_dots(
    draw: ImageDraw.ImageDraw,
    right_x: int,
    center_y: int,
    current_index: int,
    total: int,
    active_color: tuple[int, int, int],
    inactive_color: tuple[int, int, int],
) -> None:
    visible_total = min(total, 10)
    dot_r = 6
    active_half_w = 14
    gap = 12
    widths = [
        active_half_w * 2 if idx == current_index else dot_r * 2
        for idx in range(1, visible_total + 1)
    ]
    total_w = sum(widths) + gap * max(0, visible_total - 1)
    cursor_x = right_x - total_w
    for idx, item_w in enumerate(widths, start=1):
        color = active_color if idx == current_index else inactive_color
        if idx == current_index:
            draw.rounded_rectangle(
                [(cursor_x, center_y - dot_r), (cursor_x + item_w, center_y + dot_r)],
                radius=dot_r,
                fill=color,
            )
        else:
            draw.ellipse(
                [(cursor_x, center_y - dot_r), (cursor_x + item_w, center_y + dot_r)],
                fill=color,
            )
        cursor_x += item_w + gap


def _create_gradient_background(
    width: int,
    height: int,
    top_rgb: tuple[int, int, int],
    bottom_rgb: tuple[int, int, int],
) -> Image.Image:
    base = Image.new("RGB", (width, height), top_rgb)
    draw = ImageDraw.Draw(base)
    denom = max(1, height - 1)
    for y in range(height):
        ratio = y / denom
        color = tuple(int(top_rgb[i] + (bottom_rgb[i] - top_rgb[i]) * ratio) for i in range(3))
        draw.line([(0, y), (width, y)], fill=color)
    return base


def _load_font(size: int, bold: bool, use_cjk: bool) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [CJK_BOLD_FONT, CJK_REGULAR_FONT, LATIN_BOLD_FONT, LATIN_REGULAR_FONT]
        if use_cjk
        else (
            [LATIN_BOLD_FONT, LATIN_REGULAR_FONT, CJK_BOLD_FONT]
            if bold
            else [LATIN_REGULAR_FONT, LATIN_BOLD_FONT, CJK_REGULAR_FONT]
        )
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()
