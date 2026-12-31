"""End-to-end free slideshow translation pipeline: OCR once -> Translate -> Render in-place."""

from __future__ import annotations

import io
import os
import tempfile
import uuid
import zipfile
from pathlib import Path

from ai_news_translator.models import BatchResult, JobResult, SlideRegions, SlideResult, TranslateOptions
from ai_news_translator.ocr import extract_slides_parallel, load_images_from_uploads
from ai_news_translator.renderer import render_deck_parallel
from ai_news_translator.translator import resolve_folder_code, translate_deck
from ai_news_translator.verifier import CheckerMode, verify_deck

DEFAULT_JOBS_DIR = Path(
    os.environ.get("AI_NEWS_TRANSLATOR_JOBS_DIR", str(Path(tempfile.gettempdir()) / "ai_news_translator_jobs"))
)


def run_job(
    source_images: list[bytes],
    extracted_slides: list[SlideRegions],
    options: TranslateOptions,
    jobs_dir: Path = DEFAULT_JOBS_DIR,
    verify: bool = False,
    checker: CheckerMode = "auto",
) -> JobResult:
    """Translate already-extracted slides for one language and render in-place PNGs + ZIP."""
    translated_slides, provider = translate_deck(extracted_slides, options)

    verification = (
        verify_deck(
            original_slides=extracted_slides,
            translated_slides=translated_slides,
            target_language=options.target_language,
            source_language=options.source_language,
            preserve_terms=options.preserve_terms,
            checker=checker,
        )
        if verify
        else None
    )

    job_id = uuid.uuid4().hex[:12]
    job_dir = jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    rendered_pngs, zip_bytes = render_deck_parallel(source_images, translated_slides, options)
    for filename, png in rendered_pngs:
        (job_dir / filename).write_bytes(png)
    (job_dir / "slides.zip").write_bytes(zip_bytes)

    slide_results = [
        SlideResult(
            index=orig.index,
            original_lines=[r.text for r in orig.regions if not r.is_small_badge and r.text],
            translated_lines=[r.text for r in trans.regions if not r.is_small_badge and r.text],
            matched_fonts=[r.matched_font for r in trans.regions if r.matched_font and not r.is_small_badge],
            image_filename=filename,
            image_url=f"/api/jobs/{job_id}/slides/{orig.index}.png",
        )
        for orig, trans, (filename, _) in zip(extracted_slides, translated_slides, rendered_pngs)
    ]

    return JobResult(
        job_id=job_id,
        source_language=options.source_language,
        target_language=options.target_language,
        translator_used=provider,
        slide_count=len(slide_results),
        slides=slide_results,
        zip_download_url=f"/api/jobs/{job_id}/download.zip",
        verification=verification,
    )


def translate_images(
    files: list[tuple[str, bytes]],
    target_languages: list[str],
    source_language: str = "auto",
    brand_handle: str | None = None,
    preserve_terms: list[str] | None = None,
    jobs_dir: Path = DEFAULT_JOBS_DIR,
    verify: bool = False,
    checker: CheckerMode = "auto",
) -> JobResult | BatchResult:
    """Extract text once from uploaded images/ZIP and translate into one or many languages."""
    langs = [lang.strip() for lang in target_languages if lang.strip()]
    if not langs:
        raise ValueError("Provide at least one target language.")

    ordered = load_images_from_uploads(files)
    source_images = [data for _, data in ordered]
    extracted = extract_slides_parallel(ordered)

    base_opts = TranslateOptions(
        target_language=langs[0],
        source_language=source_language,
        brand_handle=brand_handle,
        preserve_terms=preserve_terms or [],
    )

    if len(langs) == 1:
        return run_job(source_images, extracted, base_opts, jobs_dir=jobs_dir, verify=verify, checker=checker)

    batch_id = uuid.uuid4().hex[:12]
    batch_dir = jobs_dir / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    results: list[JobResult] = []
    zip_buf = io.BytesIO()
    used_folders: set[str] = set()

    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as bzf:
        for lang in langs:
            res = run_job(
                source_images,
                extracted,
                base_opts.model_copy(update={"target_language": lang}),
                jobs_dir=jobs_dir,
                verify=verify,
                checker=checker,
            )
            results.append(res)
            folder = resolve_folder_code(lang)
            if folder in used_folders:
                folder = f"{folder}_{len(results)}"
            used_folders.add(folder)

            job_dir = jobs_dir / res.job_id
            for s in res.slides:
                bzf.writestr(f"{folder}/{s.image_filename}", (job_dir / s.image_filename).read_bytes())

    (batch_dir / "batch.zip").write_bytes(zip_buf.getvalue())

    return BatchResult(
        batch_id=batch_id,
        source_language=source_language,
        target_languages=langs,
        translator_used=results[0].translator_used,
        slide_count=len(extracted),
        results=results,
        batch_zip_download_url=f"/api/jobs/{batch_id}/batch.zip",
    )
