"""Stage 1: Extract structured slide text from numbered PNGs/ZIPs, PPTX decks, or text/markdown."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ai_news_translator.models import SlideContent

DRAWINGML_NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
SLIDE_XML_PATTERN = re.compile(r"^ppt/slides/slide(\d+)\.xml$")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
NATURAL_SPLIT_RE = re.compile(r"(\d+)")


class ExtractionError(RuntimeError):
    """Raised when text cannot be extracted from the uploaded slideshow."""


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
                slides.append(
                    SlideContent(
                        index=idx,
                        headline=f"Slide {idx}",
                        body_lines=[],
                    )
                )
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
    """Extract slide text from ordered slide images using Vision AI or local OCR."""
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
        elif openai_key:
            slide = _extract_image_with_openai(img_bytes, mime, idx, openai_key)
        elif tesseract_bin:
            slide = _extract_image_with_tesseract(img_bytes, filename, idx, tesseract_bin)
        else:
            raise ExtractionError(
                "Image text extraction requires GEMINI_API_KEY, OPENAI_API_KEY, or a local "
                "'tesseract' binary. Set GEMINI_API_KEY or OPENAI_API_KEY for high-accuracy "
                "Instagram slide OCR, or upload .pptx / .md / .json to test offline."
            )
        slides.append(slide)
    return slides


def extract_slides_from_uploads(files: list[tuple[str, bytes]]) -> tuple[list[SlideContent], bytes | None]:
    """Detect uploaded file type(s) and extract slides plus optional raw PPTX bytes."""
    if not files:
        raise ExtractionError(
            "Please upload at least one slideshow file (.zip of PNGs, numbered .png/.jpg slides, .pptx, .md/.txt, or .json)."
        )

    first_name, first_bytes = files[0]
    ext = Path(first_name).suffix.lower()

    if len(files) == 1 and ext == ".pptx":
        return extract_slides_from_pptx_bytes(first_bytes), first_bytes

    if len(files) == 1 and ext == ".zip":
        zip_images = extract_images_from_zip_bytes(first_bytes)
        return extract_slides_from_images(zip_images), None

    if len(files) == 1 and ext in {".txt", ".md", ".markdown"}:
        return extract_slides_from_text(first_bytes.decode("utf-8", errors="replace")), None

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
        return slides, None

    if all(Path(name).suffix.lower() in IMAGE_EXTENSIONS for name, _ in files):
        return extract_slides_from_images(files), None

    raise ExtractionError(
        f"Unsupported upload format '{ext}'. Supported inputs: numbered slide images (.png/.jpg/.webp), "
        ".zip folder of slide images, .pptx, .md/.txt, or .json."
    )


def _guess_image_mime(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "image/png")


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


def _extract_image_with_tesseract(img_bytes: bytes, filename: str, index: int, tesseract_bin: str) -> SlideContent:
    suffix = Path(filename).suffix or ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(img_bytes)
        tmp.flush()
        proc = subprocess.run(
            [tesseract_bin, tmp.name, "stdout"],
            capture_output=True,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        raise ExtractionError(f"Tesseract OCR failed on slide {index}: {proc.stderr.strip()}")
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return SlideContent(index=index, headline=f"Slide {index}", body_lines=[])
    return SlideContent(index=index, headline=lines[0], body_lines=lines[1:])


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
