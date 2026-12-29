"""End-to-end slideshow translation pipeline: Extract -> Translate -> Reformat."""

from __future__ import annotations

import io
import os
import tempfile
import uuid
import zipfile
from pathlib import Path

from PIL import Image

from ai_news_translator.extractor import extract_uploads
from ai_news_translator.formatter import reformat_pptx_bytes, render_deck_zip
from ai_news_translator.models import (
    BatchPipelineResult,
    PipelineResult,
    RenderedSlide,
    SlideContent,
    TranslationParams,
)
from ai_news_translator.translator import get_translator, resolve_language_code

DEFAULT_JOBS_DIR = Path(
    os.environ.get("AI_NEWS_TRANSLATOR_JOBS_DIR", str(Path(tempfile.gettempdir()) / "ai_news_translator_jobs"))
)


def run_slide_pipeline(
    slides: list[SlideContent],
    params: TranslationParams,
    original_pptx: bytes | None = None,
    source_images: list[bytes] | None = None,
    jobs_dir: Path = DEFAULT_JOBS_DIR,
) -> PipelineResult:
    """Translate structured slides and render social-media outputs into a job directory."""
    translator = get_translator(params.translator_provider)
    translated_slides = translator.translate_slides(slides, params)

    job_id = uuid.uuid4().hex[:12]
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    rendered_pngs, zip_bytes = render_deck_zip(
        translated_slides,
        params,
        source_images=source_images,
    )
    for filename, png_bytes in rendered_pngs:
        (job_dir / filename).write_bytes(png_bytes)
    (job_dir / "slides.zip").write_bytes(zip_bytes)

    if rendered_pngs:
        with Image.open(io.BytesIO(rendered_pngs[0][1])) as first_img:
            dimensions = first_img.size
    else:
        dimensions = params.platform.dimensions

    pptx_download_url: str | None = None
    if original_pptx is not None and params.output_format in {"pptx", "both"}:
        translated_pptx = reformat_pptx_bytes(original_pptx, translated_slides)
        (job_dir / "translated.pptx").write_bytes(translated_pptx)
        pptx_download_url = f"/api/jobs/{job_id}/translated.pptx"

    rendered_records = [
        RenderedSlide(
            index=orig.index,
            original=orig,
            translated=trans,
            image_filename=filename,
            image_url=f"/api/jobs/{job_id}/slides/{orig.index}.png",
        )
        for orig, trans, (filename, _) in zip(slides, translated_slides, rendered_pngs)
    ]

    return PipelineResult(
        job_id=job_id,
        source_language=params.source_language,
        target_language=params.target_language,
        translator_used=translator.provider_name,
        platform=params.platform,
        theme=params.theme,
        tone=params.tone,
        dimensions=dimensions,
        slide_count=len(rendered_records),
        slides=rendered_records,
        zip_download_url=f"/api/jobs/{job_id}/download.zip",
        pptx_download_url=pptx_download_url,
    )


def run_upload_pipeline(
    files: list[tuple[str, bytes]],
    params: TranslationParams,
    jobs_dir: Path = DEFAULT_JOBS_DIR,
) -> PipelineResult:
    """Run Extract -> Translate -> Reformat on uploaded slideshow files."""
    extracted = extract_uploads(files)
    return run_slide_pipeline(
        slides=extracted.slides,
        params=params,
        original_pptx=extracted.original_pptx,
        source_images=extracted.source_images,
        jobs_dir=jobs_dir,
    )


def run_batch_slide_pipeline(
    slides: list[SlideContent],
    target_languages: list[str],
    base_params: TranslationParams,
    original_pptx: bytes | None = None,
    source_images: list[bytes] | None = None,
    jobs_dir: Path = DEFAULT_JOBS_DIR,
) -> BatchPipelineResult:
    """Translate an already-extracted slide deck into multiple target languages in one batch."""
    cleaned_langs = [lang.strip() for lang in target_languages if lang.strip()]
    if not cleaned_langs:
        raise ValueError("Provide at least one target language.")

    batch_id = uuid.uuid4().hex[:12]
    batch_dir = jobs_dir / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    results: list[PipelineResult] = []
    zip_buf = io.BytesIO()
    used_folders: set[str] = set()

    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as batch_zf:
        for lang in cleaned_langs:
            lang_params = base_params.model_copy(update={"target_language": lang})
            res = run_slide_pipeline(
                slides=slides,
                params=lang_params,
                original_pptx=original_pptx,
                source_images=source_images,
                jobs_dir=jobs_dir,
            )
            results.append(res)

            folder = resolve_language_code(lang).lower()
            if folder in used_folders:
                folder = f"{folder}_{len(results)}"
            used_folders.add(folder)

            job_dir = jobs_dir / res.job_id
            for slide in res.slides:
                slide_path = job_dir / slide.image_filename
                batch_zf.writestr(f"{folder}/{slide.image_filename}", slide_path.read_bytes())

    (batch_dir / "batch.zip").write_bytes(zip_buf.getvalue())

    return BatchPipelineResult(
        batch_id=batch_id,
        source_language=base_params.source_language,
        target_languages=cleaned_langs,
        translator_used=results[0].translator_used,
        slide_count=len(slides),
        results=results,
        batch_zip_download_url=f"/api/jobs/{batch_id}/batch.zip",
    )


def run_batch_upload_pipeline(
    files: list[tuple[str, bytes]],
    target_languages: list[str],
    base_params: TranslationParams,
    jobs_dir: Path = DEFAULT_JOBS_DIR,
) -> BatchPipelineResult:
    """Extract slides once from uploaded files and translate/reformat for many target languages."""
    extracted = extract_uploads(files)
    return run_batch_slide_pipeline(
        slides=extracted.slides,
        target_languages=target_languages,
        base_params=base_params,
        original_pptx=extracted.original_pptx,
        source_images=extracted.source_images,
        jobs_dir=jobs_dir,
    )
