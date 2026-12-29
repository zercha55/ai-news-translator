"""Stage 1: Extract structured slide text & pixel bounding boxes from images, PPTX, or text."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ai_news_translator.models import SlideContent, TextRegion

DRAWINGML_NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
SLIDE_XML_PATTERN = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
NATURAL_SPLIT_RE = re.compile(r"(\d+)")


class ExtractionError(RuntimeError):
    """Raised when text cannot be extracted from the uploaded slideshow."""


@dataclass(frozen=True)
class ExtractionOutput:
    """Extracted slides plus optional raw PPTX or ordered source image bytes."""

    slides: list[SlideContent]
    original_pptx: bytes | None = None
    source_images: list[bytes] | None = None


def natural_sort_key(filename: str) -> list[int | str]:
    """Sort slide filenames naturally so '1.png', '2.png', ..., '10.png' stay in order."""
    stem = Path(filename).name.lower()
    return [int(part) if part.isdigit() else part for part in NATURAL_SPLIT_RE.split(stem)]


def sort_slide_files(files: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    """Return uploaded/discovered slide files ordered naturally by filename."""
    return sorted(files, key=lambda item: natural_sort_key(item[0]))


def load_slide_images_from_folder(folder: Path) -> list[tuple[str, bytes]]:
    """Load all slide images inside a directory in natural numeric order (1.png, 2.png, ...)."""
    if not folder.is_dir():
        raise ExtractionError(f"Slide folder not found: {folder}")

    image_paths = [
        p
        for p in folder.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not image_paths:
        raise ExtractionError(
            f"No slide images ({', '.join(sorted(IMAGE_EXTENSIONS))}) found in folder: {folder}"
        )

    image_paths.sort(key=lambda p: natural_sort_key(p.name))
    return [(p.name, p.read_bytes()) for p in image_paths]


def extract_images_from_zip_bytes(data: bytes) -> list[tuple[str, bytes]]:
    """Extract and naturally sort slide images from a .zip folder of PNG/JPG/WebP slides."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ExtractionError("Uploaded .zip file is not a valid ZIP archive.") from exc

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
        raise ExtractionError(
            "No slide images (.png/.jpg/.webp) were found inside the uploaded .zip archive."
        )
    return sort_slide_files(images)


def extract_slides_from_pptx_bytes(data: bytes) -> list[SlideContent]:
    """Extract ordered slides from a .pptx archive using stdlib zipfile + XML parsing."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ExtractionError("Uploaded .pptx file is not a valid PowerPoint archive.") from exc

    slide_entries: list[tuple[int, str]] = []
    with archive:
        for name in archive.namelist():
            match = SLIDE_XML_PATTERN.match(name)
            if match:
                slide_entries.append((int(match.group(1)), name))
        slide_entries.sort(key=lambda item: item[0])

        if not slide_entries:
            raise ExtractionError("No slides were found inside the uploaded .pptx file.")

        slides: list[SlideContent] = []
        for idx, (_, entry_name) in enumerate(slide_entries, start=1):
            xml_bytes = archive.read(entry_name)
            paragraphs = _extract_paragraphs_from_slide_xml(xml_bytes)
            if not paragraphs:
                slides.append(SlideContent(index=idx, headline=f"Slide {idx}", body_lines=[]))
            else:
                slides.append(
                    SlideContent(
                        index=idx,
                        headline=paragraphs[0],
                        body_lines=paragraphs[1:],
                    )
                )
        return slides


def _extract_paragraphs_from_slide_xml(xml_bytes: bytes) -> list[str]:
    """Extract non-empty paragraph strings from a single PPTX slide XML document."""
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for paragraph in root.findall(".//a:p", DRAWINGML_NS):
        runs = [node.text for node in paragraph.findall(".//a:t", DRAWINGML_NS) if node.text]
        text = "".join(runs).strip()
        if text:
            paragraphs.append(text)
    return paragraphs


def extract_slides_from_text(text: str) -> list[SlideContent]:
    """Parse plain text or Markdown slides separated by '---' lines."""
    raw_blocks = [block.strip() for block in re.split(r"(?m)^\s*---+\s*$", text) if block.strip()]
    if not raw_blocks:
        raise ExtractionError("No slide text found in uploaded text/markdown file.")

    slides: list[SlideContent] = []
    for idx, block in enumerate(raw_blocks, start=1):
        lines = [line.strip().lstrip("#").strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        headline = lines[0]
        body_lines = [re.sub(r"^[-*•]\s+", "", line) for line in lines[1:]]
        slides.append(SlideContent(index=idx, headline=headline, body_lines=body_lines))

    if not slides:
        raise ExtractionError("Uploaded text did not contain any readable slides.")
    return slides


def extract_slides_from_images(images: list[tuple[str, bytes]]) -> list[SlideContent]:
    """Extract slide text (and pixel regions when using Tesseract) from ordered slide images."""
    if not images:
        raise ExtractionError("No slide images were provided.")

    ordered_images = sort_slide_files(images)
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    tesseract_bin = shutil.which("tesseract")

    slides: list[SlideContent] = []
    for idx, (filename, img_bytes) in enumerate(ordered_images, start=1):
        mime = _guess_image_mime(filename)
        if gemini_key:
            slide = _extract_image_with_gemini(img_bytes, mime, idx, gemini_key)
            if tesseract_bin:
                tess_slide = _extract_image_with_tesseract(img_bytes, filename, idx, tesseract_bin)
                slide = slide.model_copy(update={"regions": tess_slide.regions})
        elif openai_key:
            slide = _extract_image_with_openai(img_bytes, mime, idx, openai_key)
            if tesseract_bin:
                tess_slide = _extract_image_with_tesseract(img_bytes, filename, idx, tesseract_bin)
                slide = slide.model_copy(update={"regions": tess_slide.regions})
        elif tesseract_bin:
            slide = _extract_image_with_tesseract(img_bytes, filename, idx, tesseract_bin)
        else:
            raise ExtractionError(
                "Image text extraction requires local 'tesseract', GEMINI_API_KEY, or OPENAI_API_KEY."
            )
        slides.append(slide)
    return slides


def extract_uploads(files: list[tuple[str, bytes]]) -> ExtractionOutput:
    """Detect uploaded file type(s) and return extracted slides plus original PPTX or images."""
    if not files:
        raise ExtractionError(
            "Please upload at least one slideshow file (.zip of PNGs, numbered .png/.jpg slides, .pptx, .md/.txt, or .json)."
        )

    first_name, first_bytes = files[0]
    ext = Path(first_name).suffix.lower()

    if len(files) == 1 and ext == ".pptx":
        return ExtractionOutput(
            slides=extract_slides_from_pptx_bytes(first_bytes),
            original_pptx=first_bytes,
        )

    if len(files) == 1 and ext == ".zip":
        zip_images = extract_images_from_zip_bytes(first_bytes)
        return ExtractionOutput(
            slides=extract_slides_from_images(zip_images),
            source_images=[img_bytes for _, img_bytes in zip_images],
        )

    if len(files) == 1 and ext in {".txt", ".md", ".markdown"}:
        return ExtractionOutput(
            slides=extract_slides_from_text(first_bytes.decode("utf-8", errors="replace")),
        )

    if len(files) == 1 and ext == ".json":
        try:
            payload = json.loads(first_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ExtractionError(f"Invalid JSON slideshow file: {exc}") from exc
        raw_slides = payload.get("slides", payload) if isinstance(payload, dict) else payload
        if not isinstance(raw_slides, list) or not raw_slides:
            raise ExtractionError("JSON file must contain a non-empty list of slides.")
        slides = [
            SlideContent(
                index=item.get("index", idx),
                headline=item["headline"],
                body_lines=item.get("body_lines", []),
                footer_note=item.get("footer_note"),
            )
            for idx, item in enumerate(raw_slides, start=1)
        ]
        return ExtractionOutput(slides=slides)

    if all(Path(name).suffix.lower() in IMAGE_EXTENSIONS for name, _ in files):
        ordered = sort_slide_files(files)
        return ExtractionOutput(
            slides=extract_slides_from_images(ordered),
            source_images=[img_bytes for _, img_bytes in ordered],
        )

    raise ExtractionError(
        f"Unsupported upload format '{ext}'. Supported inputs: numbered slide images (.png/.jpg/.webp), "
        ".zip folder of slide images, .pptx, .md/.txt, or .json."
    )


def extract_slides_from_uploads(files: list[tuple[str, bytes]]) -> tuple[list[SlideContent], bytes | None]:
    """Backwards-compatible wrapper returning (slides, original_pptx)."""
    result = extract_uploads(files)
    return result.slides, result.original_pptx


def _guess_image_mime(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "image/png")


@dataclass
class _OcrWord:
    x0: int
    y0: int
    x1: int
    y1: int
    conf: float
    text: str

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass
class _OcrLine:
    words: list[_OcrWord]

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


def _extract_image_with_tesseract(
    img_bytes: bytes,
    filename: str,
    index: int,
    tesseract_bin: str,
) -> SlideContent:
    """Run Tesseract TSV OCR, filter UI/icon noise, and group lines into paragraph TextRegions."""
    with Image.open(io.BytesIO(img_bytes)) as im:
        img_w, img_h = im.size

    suffix = Path(filename).suffix or ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(img_bytes)
        tmp.flush()
        proc = subprocess.run(
            [tesseract_bin, tmp.name, "stdout", "tsv"],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise ExtractionError(f"Tesseract OCR failed on slide {index}: {proc.stderr.strip()}")

    words = _parse_tesseract_tsv(proc.stdout, img_w, img_h)
    regions = _group_words_into_regions(words, img_w, img_h)

    if not regions:
        return SlideContent(index=index, headline=f"Slide {index}", body_lines=[], regions=[])

    # Pick the largest non-badge region as the primary headline
    content_regions = [r for r in regions if not r.is_small_badge]
    primary = max(content_regions, key=lambda r: (r.font_height, len(r.text))) if content_regions else regions[0]
    other_lines = [r.text for r in content_regions if r is not primary]

    return SlideContent(
        index=index,
        headline=primary.text,
        body_lines=other_lines,
        regions=regions,
    )


def _parse_tesseract_tsv(tsv_text: str, img_w: int, img_h: int) -> list[_OcrWord]:
    words: list[_OcrWord] = []
    for raw_line in tsv_text.splitlines()[1:]:
        cols = raw_line.split("\t")
        if len(cols) < 12:
            continue
        text = cols[11].strip()
        if not text:
            continue
        try:
            left = int(cols[6])
            top = int(cols[7])
            width = int(cols[8])
            height = int(cols[9])
            conf = float(cols[10])
        except ValueError:
            continue

        if conf < 30.0 or width <= 0 or height <= 0:
            continue
        # Drop pure symbol noise (e.g. stray borders/icons)
        if not re.search(r"[A-Za-z0-9\u00C0-\u024F\u3000-\u9fff\uac00-\ud7af]", text):
            continue
        # Drop Instagram mute/audio/UI corner icons (e.g. bottom-right circle icon read as 'rb)')
        if left > img_w * 0.84 and top > img_h * 0.86 and width < img_w * 0.12 and conf < 75.0:
            continue
        if conf < 55.0 and re.search(r"[)\]}|]{1}$", text) and len(text) <= 4:
            continue

        words.append(
            _OcrWord(
                x0=left,
                y0=top,
                x1=left + width,
                y1=top + height,
                conf=conf,
                text=text,
            )
        )
    return words


def _group_words_into_regions(words: list[_OcrWord], img_w: int, img_h: int) -> list[TextRegion]:
    if not words:
        return []

    # Step 1: Cluster words into visual horizontal rows by vertical overlap first
    sorted_by_y = sorted(words, key=lambda w: (w.cy, w.x0))
    raw_rows: list[list[_OcrWord]] = []
    for word in sorted_by_y:
        placed = False
        for row in raw_rows:
            row_h = statistics.median(w.height for w in row)
            row_cy = statistics.median(w.cy for w in row)
            same_row = abs(word.cy - row_cy) <= max(row_h, word.height) * 0.6
            similar_size = 0.55 <= (word.height / max(1.0, row_h)) <= 1.8
            if same_row and similar_size:
                row.append(word)
                placed = True
                break
        if not placed:
            raw_rows.append([word])

    # Sort each row left-to-right and split only when adjacent words have a wide column gap
    lines: list[_OcrLine] = []
    for row in raw_rows:
        row.sort(key=lambda w: w.x0)
        row_h = max(12.0, statistics.median(w.height for w in row))
        segment: list[_OcrWord] = [row[0]]
        for word in row[1:]:
            gap = word.x0 - segment[-1].x1
            if gap > row_h * 2.8:
                lines.append(_OcrLine(words=segment))
                segment = [word]
            else:
                segment.append(word)
        lines.append(_OcrLine(words=segment))

    lines.sort(key=lambda ln: (ln.y0, ln.x0))

    # Step 2: Merge vertically adjacent lines with matching font height into paragraph blocks
    groups: list[list[_OcrLine]] = []
    for line in lines:
        if not groups:
            groups.append([line])
            continue
        prev_group = groups[-1]
        prev_line = prev_group[-1]
        avg_h = statistics.median(ln.height for ln in prev_group)
        size_ratio = line.height / max(1, avg_h)
        vertical_gap = line.y0 - prev_line.y1

        if 0.72 <= size_ratio <= 1.38 and -avg_h * 0.3 <= vertical_gap <= avg_h * 1.15:
            prev_group.append(line)
        else:
            groups.append([line])

    max_font_h = max(int(statistics.median(ln.height for ln in g)) for g in groups)
    regions: list[TextRegion] = []

    for g_idx, group in enumerate(groups):
        x0 = min(ln.x0 for ln in group)
        y0 = min(ln.y0 for ln in group)
        x1 = max(ln.x1 for ln in group)
        y1 = max(ln.y1 for ln in group)
        font_h = max(12, int(statistics.median(ln.height for ln in group)))
        merged_text = " ".join(ln.text for ln in group).strip()

        # Detect centered vs left-aligned text
        line_centers = [((ln.x0 + ln.x1) / 2.0) for ln in group]
        avg_center_offset = statistics.mean(abs(cx - (img_w / 2.0)) for cx in line_centers)
        align = "center" if avg_center_offset <= img_w * 0.10 else "left"

        letters = [ch for ch in merged_text if ch.isalpha()]
        is_all_caps = bool(letters) and all(ch.isupper() for ch in letters)

        # Detect small brand watermark/logo sitting above a much larger headline
        mean_conf = statistics.mean(ln.mean_conf for ln in group)
        is_above_big_headline = any(
            int(statistics.median(ln.height for ln in other)) >= font_h * 1.8
            and min(ln.y0 for ln in other) > y1
            for other in groups[g_idx + 1 :]
        )
        is_small_badge = (
            font_h < max_font_h * 0.52
            and len(group) == 1
            and len(merged_text.split()) <= 3
            and is_above_big_headline
            and (mean_conf < 85.0 or y0 < img_h * 0.72)
        )

        line_step = (
            int(statistics.median(group[i + 1].y0 - group[i].y0 for i in range(len(group) - 1)))
            if len(group) >= 2
            else None
        )
        word_samples = [
            ((w.x0, w.y0, w.x1, w.y1), w.text)
            for ln in group
            for w in ln.words
            if w.conf >= 55.0
        ]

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


def _extract_image_with_gemini(img_bytes: bytes, mime: str, index: int, api_key: str) -> SlideContent:
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    prompt = (
        "Extract all readable text from this Instagram/social-media slideshow image. "
        "Return strict JSON with keys: "
        '{"headline": string, "body_lines": [string], "footer_note": string or null}. '
        "Keep the original language verbatim; do not translate yet. Ignore watermark handles unless they are a source credit."
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime, "data": base64.b64encode(img_bytes).decode("ascii")}},
                ]
            }
        ],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    raw = _post_json(url, payload, headers={"x-goog-api-key": api_key})
    try:
        text = raw["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        raise ExtractionError(f"Gemini vision returned an unexpected response for slide {index}.") from exc
    return SlideContent(
        index=index,
        headline=(parsed.get("headline") or f"Slide {index}").strip(),
        body_lines=[str(line).strip() for line in parsed.get("body_lines", []) if str(line).strip()],
        footer_note=parsed.get("footer_note") or None,
    )


def _extract_image_with_openai(img_bytes: bytes, mime: str, index: int, api_key: str) -> SlideContent:
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    data_url = f"data:{mime};base64,{base64.b64encode(img_bytes).decode('ascii')}"
    payload = {
        "model": model,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Extract all readable text from this Instagram/social-media slideshow image in its original language. "
                            'Return JSON: {"headline": string, "body_lines": [string], "footer_note": string or null}.'
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    }
    raw = _post_json(
        "https://api.openai.com/v1/chat/completions",
        payload,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        text = raw["choices"][0]["message"]["content"]
        parsed = json.loads(text)
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        raise ExtractionError(f"OpenAI vision returned an unexpected response for slide {index}.") from exc
    return SlideContent(
        index=index,
        headline=(parsed.get("headline") or f"Slide {index}").strip(),
        body_lines=[str(line).strip() for line in parsed.get("body_lines", []) if str(line).strip()],
        footer_note=parsed.get("footer_note") or None,
    )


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
        with urllib.request.urlopen(req, timeout=45) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ExtractionError(f"Vision API request failed: {exc}") from exc
