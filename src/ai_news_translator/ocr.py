"""Local free OCR (Tesseract TSV) and slide image loader with natural numeric ordering."""

from __future__ import annotations

import io
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ai_news_translator.models import SlideRegions, TextRegion

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
NATURAL_SPLIT_RE = re.compile(r"(\d+)")
ALPHA_NUM_RE = re.compile(r"[A-Za-z0-9\u00C0-\u024F\u3000-\u9fff\uac00-\ud7af]")


class OcrError(RuntimeError):
    """Raised when slide images cannot be loaded or read."""


def natural_sort_key(filename: str) -> list[int | str]:
    """Sort '1.png', '2.png', ..., '10.png' in true numeric order."""
    name = Path(filename).name.lower()
    return [int(p) if p.isdigit() else p for p in NATURAL_SPLIT_RE.split(name)]


def load_images_from_folder(folder: Path) -> list[tuple[str, bytes]]:
    """Read all slide images in a folder sorted naturally."""
    if not folder.is_dir():
        raise OcrError(f"Folder not found: {folder}")
    paths = [
        p
        for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not paths:
        raise OcrError(f"No slide images found in {folder}")
    paths.sort(key=lambda p: natural_sort_key(p.name))
    return [(p.name, p.read_bytes()) for p in paths]


def load_images_from_uploads(files: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    """Accept numbered PNG/JPG/WebP uploads or a .zip folder of slide images."""
    if not files:
        raise OcrError("Upload slide images (1.png, 2.png, ...) or a .zip archive.")

    if len(files) == 1 and Path(files[0][0]).suffix.lower() == ".zip":
        return _extract_zip_images(files[0][1])

    images = [(name, data) for name, data in files if Path(name).suffix.lower() in IMAGE_EXTENSIONS]
    if not images:
        raise OcrError("Only image files (.png, .jpg, .webp) or a .zip of images are supported.")
    return sorted(images, key=lambda item: natural_sort_key(item[0]))


def _extract_zip_images(zip_bytes: bytes) -> list[tuple[str, bytes]]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise OcrError("Invalid .zip file.") from exc

    images: list[tuple[str, bytes]] = []
    with archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if any(part == "__MACOSX" or part.startswith(".") for part in parts):
                continue
            if Path(info.filename).suffix.lower() in IMAGE_EXTENSIONS:
                images.append((Path(info.filename).name, archive.read(info.filename)))

    if not images:
        raise OcrError("No slide images found inside the .zip archive.")
    return sorted(images, key=lambda item: natural_sort_key(item[0]))


def extract_slides_parallel(images: list[tuple[str, bytes]]) -> list[SlideRegions]:
    """Run local Tesseract TSV OCR across all slides in parallel."""
    tesseract_bin = shutil.which("tesseract")
    if not tesseract_bin:
        raise OcrError("Tesseract OCR is not installed (install package 'tesseract-ocr').")

    if len(images) == 1:
        return [_ocr_single_slide(1, images[0][0], images[0][1], tesseract_bin)]

    workers = min(len(images), max(2, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_ocr_single_slide, idx, name, data, tesseract_bin)
            for idx, (name, data) in enumerate(images, start=1)
        ]
        return [f.result() for f in futures]


@dataclass
class _Word:
    x0: int
    y0: int
    x1: int
    y1: int
    conf: float
    text: str

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5


@dataclass
class _Line:
    words: list[_Word]

    @property
    def x0(self) -> int:
        return min(w.x0 for w in self.words)

    @property
    def y0(self) -> int:
        return min(w.y0 for w in self.words)

    @property
    def x1(self) -> int:
        return max(w.x1 for w in self.words)

    @property
    def y1(self) -> int:
        return max(w.y1 for w in self.words)

    @property
    def height(self) -> int:
        return int(statistics.median(w.height for w in self.words))

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)

    @property
    def mean_conf(self) -> float:
        return statistics.mean(w.conf for w in self.words)


OCR_MAX_WIDTH = 960


def _ocr_single_slide(index: int, filename: str, img_bytes: bytes, tesseract_bin: str) -> SlideRegions:
    with Image.open(io.BytesIO(img_bytes)) as im:
        img_w, img_h = im.size
        scale = 1.0
        if img_w > OCR_MAX_WIDTH:
            scale = img_w / float(OCR_MAX_WIDTH)
            ocr_im = im.convert("RGB").resize((OCR_MAX_WIDTH, max(1, int(round(img_h / scale)))), Image.Resampling.BILINEAR)
        else:
            ocr_im = im.convert("RGB")

    ocr_w, ocr_h = ocr_im.size
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}

    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        ocr_im.save(tmp.name, format="PNG")
        proc = subprocess.run(
            [tesseract_bin, tmp.name, "stdout", "tsv"],
            capture_output=True,
            text=True,
            env=env,
            timeout=25,
            check=False,
        )
    if proc.returncode != 0:
        raise OcrError(f"Tesseract failed on slide {index}: {proc.stderr.strip()}")

    words = _parse_tsv(proc.stdout, ocr_w, ocr_h)
    if scale != 1.0:
        words = [
            _Word(
                x0=int(round(w.x0 * scale)),
                y0=int(round(w.y0 * scale)),
                x1=int(round(w.x1 * scale)),
                y1=int(round(w.y1 * scale)),
                conf=w.conf,
                text=w.text,
            )
            for w in words
        ]
    regions = _group_words_into_regions(words, img_w, img_h)
    return SlideRegions(index=index, regions=regions)


def _parse_tsv(tsv_text: str, img_w: int, img_h: int) -> list[_Word]:
    words: list[_Word] = []
    for raw_line in tsv_text.splitlines()[1:]:
        cols = raw_line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text or not ALPHA_NUM_RE.search(text):
            continue
        try:
            left, top, width, height = int(cols[6]), int(cols[7]), int(cols[8]), int(cols[9])
            conf = float(cols[10])
        except ValueError:
            continue

        if conf < 30.0 or width <= 0 or height <= 0:
            continue
        # Ignore small UI overlay icons in the bottom-right corner (e.g. Instagram audio mute button)
        if left > img_w * 0.84 and top > img_h * 0.86 and width < img_w * 0.12 and conf < 75.0:
            continue
        if conf < 55.0 and len(text) <= 4 and text[-1] in ")]}|":
            continue

        words.append(_Word(left, top, left + width, top + height, conf, text))
    return words


def _group_words_into_regions(words: list[_Word], img_w: int, img_h: int) -> list[TextRegion]:
    if not words:
        return []

    # 1. Group words into horizontal rows by vertical center overlap
    raw_rows: list[list[_Word]] = []
    for word in sorted(words, key=lambda w: (w.cy, w.x0)):
        placed = False
        for row in raw_rows:
            row_h = statistics.median(w.height for w in row)
            row_cy = statistics.median(w.cy for w in row)
            if abs(word.cy - row_cy) <= max(row_h, word.height) * 0.6 and 0.55 <= (word.height / max(1.0, row_h)) <= 1.8:
                row.append(word)
                placed = True
                break
        if not placed:
            raw_rows.append([word])

    # 2. Sort each row left-to-right and split only across wide column gaps
    lines: list[_Line] = []
    for row in raw_rows:
        row.sort(key=lambda w: w.x0)
        row_h = max(12.0, statistics.median(w.height for w in row))
        seg = [row[0]]
        for word in row[1:]:
            if word.x0 - seg[-1].x1 > row_h * 2.8:
                lines.append(_Line(seg))
                seg = [word]
            else:
                seg.append(word)
        lines.append(_Line(seg))
    lines.sort(key=lambda ln: (ln.y0, ln.x0))

    # 3. Merge adjacent lines with matching height into full-sentence paragraph regions
    groups: list[list[_Line]] = []
    for line in lines:
        if not groups:
            groups.append([line])
            continue
        prev_group = groups[-1]
        avg_h = statistics.median(ln.height for ln in prev_group)
        gap = line.y0 - prev_group[-1].y1
        if 0.72 <= (line.height / max(1.0, avg_h)) <= 1.38 and -avg_h * 0.3 <= gap <= avg_h * 1.15:
            prev_group.append(line)
        else:
            groups.append([line])

    max_font_h = max(int(statistics.median(ln.height for ln in g)) for g in groups)
    regions: list[TextRegion] = []
    for idx, group in enumerate(groups):
        x0, y0 = min(ln.x0 for ln in group), min(ln.y0 for ln in group)
        x1, y1 = max(ln.x1 for ln in group), max(ln.y1 for ln in group)
        font_h = max(12, int(statistics.median(ln.height for ln in group)))
        merged_text = " ".join(ln.text for ln in group).strip()

        avg_center_err = statistics.mean(abs(((ln.x0 + ln.x1) * 0.5) - (img_w * 0.5)) for ln in group)
        align = "center" if avg_center_err <= img_w * 0.10 else "left"
        letters = [ch for ch in merged_text if ch.isalpha()]
        is_all_caps = bool(letters) and all(ch.isupper() for ch in letters)

        above_big = any(
            int(statistics.median(ln.height for ln in other)) >= font_h * 1.8 and min(ln.y0 for ln in other) > y1
            for other in groups[idx + 1 :]
        )
        is_small_badge = (
            font_h < max_font_h * 0.52
            and len(group) == 1
            and len(merged_text.split()) <= 3
            and above_big
            and (statistics.mean(ln.mean_conf for ln in group) < 85.0 or y0 < img_h * 0.72)
        )
        line_step = (
            int(statistics.median(group[i + 1].y0 - group[i].y0 for i in range(len(group) - 1)))
            if len(group) >= 2
            else None
        )
        word_samples = [((w.x0, w.y0, w.x1, w.y1), w.text) for ln in group for w in ln.words if w.conf >= 55.0]

        regions.append(
            TextRegion(
                bbox=(x0, y0, x1, y1),
                text=merged_text,
                font_height=font_h,
                line_step=line_step,
                align=align,
                is_all_caps=is_all_caps,
                is_small_badge=is_small_badge,
                word_samples=word_samples,
            )
        )
    return regions
