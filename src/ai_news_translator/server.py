"""Lean FastAPI backend supporting both slide image uploads and Instagram links."""

from __future__ import annotations

import os
import re
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from ai_news_translator import __version__
from ai_news_translator.instagram import (
    InstagramFetchError,
    fetch_from_image_urls,
    fetch_slides_from_link,
)
from ai_news_translator.models import BatchResult, JobResult, LineVerification, LinkTranslateRequest, VerifyRequest
from ai_news_translator.ocr import OcrError
from ai_news_translator.pipeline import DEFAULT_JOBS_DIR, translate_images
from ai_news_translator.translator import TranslationError
from ai_news_translator.verifier import CheckerMode, verify_line

JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AI News Translator</title>
  <style>
    body { margin: 0; font-family: system-ui, sans-serif; background: #0b1120; color: #f8fafc; padding: 20px; }
    .wrap { max-width: 720px; margin: 0 auto; }
    .card { background: #162038; border: 1px solid #2a3a5c; border-radius: 14px; padding: 18px; margin-bottom: 16px; }
    label { display: block; font-size: 12px; color: #94a3b8; margin: 10px 0 4px; font-weight: 600; }
    input, button { width: 100%; box-sizing: border-box; border-radius: 10px; padding: 10px 12px; font-size: 14px; }
    input { background: #0b1326; color: #f8fafc; border: 1px solid #2a3a5c; }
    button { margin-top: 14px; border: none; background: #38bdf8; color: #082f49; font-weight: 700; cursor: pointer; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 12px; }
    img { width: 100%; border-radius: 10px; border: 1px solid #2a3a5c; }
    a { color: #38bdf8; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h2 style="margin:0 0 6px;">AI News Translator</h2>
      <div style="color:#94a3b8;font-size:14px;">100% free in-place slideshow translator. Upload slide PNGs/ZIP or paste an Instagram link. <a href="/docs">API Docs</a></div>
    </div>
    <form id="f" class="card">
      <label>Instagram Link (optional — or upload PNGs below)</label>
      <input id="url" placeholder="https://www.instagram.com/p/..." />
      <label>Or Upload Slide Images (1.png, 2.png, ... or .zip)</label>
      <input id="files" type="file" multiple accept=".png,.jpg,.jpeg,.webp,.zip" />
      <div class="grid">
        <div><label>Input Language</label><input id="src" value="auto" /></div>
        <div><label>Target Language(s)</label><input id="dst" value="Spanish" /></div>
        <div><label>Your Handle (optional)</label><input id="handle" placeholder="@yourpage" /></div>
      </div>
      <button type="submit">Translate Slideshow</button>
      <div id="status" style="margin-top:12px;font-size:13px;color:#94a3b8;"></div>
    </form>
    <div id="out" class="card" style="display:none;"></div>
  </div>
  <script>
    const statusEl = document.getElementById("status");
    const outEl = document.getElementById("out");
    document.getElementById("f").addEventListener("submit", async (e) => {
      e.preventDefault();
      const url = document.getElementById("url").value.trim();
      const files = document.getElementById("files").files;
      const src = document.getElementById("src").value.trim() || "auto";
      const dst = document.getElementById("dst").value.trim() || "Spanish";
      const handle = document.getElementById("handle").value.trim() || null;
      statusEl.textContent = "Translating...";
      try {
        let res;
        if (files.length) {
          const fd = new FormData();
          for (const f of files) fd.append("files", f);
          fd.append("target_languages", dst);
          fd.append("source_language", src);
          if (handle) fd.append("brand_handle", handle);
          res = await fetch("/api/translate/images", { method: "POST", body: fd });
        } else if (url) {
          res = await fetch("/api/translate/link", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              url,
              source_language: src,
              target_languages: dst.split(",").map(s => s.trim()).filter(Boolean),
              brand_handle: handle,
            }),
          });
        } else {
          throw new Error("Paste an Instagram link or upload slide PNGs.");
        }
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed");
        statusEl.textContent = "Done!";
        const jobs = data.results || [data];
        const dl = data.batch_zip_download_url || data.zip_download_url;
        outEl.style.display = "block";
        outEl.innerHTML = `<a href="${dl}"><strong>Download Translated ZIP</strong></a>` +
          jobs.map(j => `<h4>${j.target_language}</h4><div class="grid">` +
            j.slides.map(s => `<img src="${s.image_url}" />`).join("") + `</div>`).join("");
      } catch (err) {
        statusEl.textContent = "Error: " + err.message;
      }
    });
  </script>
</body>
</html>"""


def create_app(jobs_dir: Path = DEFAULT_JOBS_DIR) -> FastAPI:
    app = FastAPI(title="AI News Translator", version=__version__)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(INDEX_HTML)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/api/translate/images", response_model=JobResult | BatchResult)
    async def api_translate_images(
        files: list[UploadFile] = File(...),
        target_languages: str = Form(...),
        source_language: str = Form("auto"),
        brand_handle: str | None = Form(None),
        preserve_terms: str = Form(""),
        verify: bool = Form(False),
        checker: CheckerMode = Form("auto"),
    ) -> JobResult | BatchResult:
        uploaded = [(f.filename or "slide.png", await f.read()) for f in files]
        langs = [s.strip() for s in target_languages.split(",") if s.strip()]
        terms = [t.strip() for t in preserve_terms.split(",") if t.strip()]
        try:
            return translate_images(
                files=uploaded,
                target_languages=langs,
                source_language=source_language,
                brand_handle=brand_handle.strip() if brand_handle and brand_handle.strip() else None,
                preserve_terms=terms,
                jobs_dir=jobs_dir,
                verify=verify,
                checker=checker,
            )
        except (OcrError, TranslationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/translate/link", response_model=JobResult | BatchResult)
    def api_translate_link(req: LinkTranslateRequest) -> JobResult | BatchResult:
        try:
            if req.url:
                images = fetch_slides_from_link(req.url)
            elif req.image_urls:
                images = fetch_from_image_urls(req.image_urls)
            else:
                raise HTTPException(status_code=400, detail="Provide 'url' or 'image_urls'.")

            return translate_images(
                files=images,
                target_languages=req.target_languages,
                source_language=req.source_language,
                brand_handle=req.brand_handle,
                preserve_terms=req.preserve_terms,
                jobs_dir=jobs_dir,
            )
        except (InstagramFetchError, OcrError, TranslationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/verify", response_model=LineVerification)
    def api_verify(req: VerifyRequest) -> LineVerification:
        try:
            return verify_line(
                original_text=req.original_text,
                translated_text=req.translated_text,
                target_language=req.target_language,
                source_language=req.source_language,
                preserve_terms=req.preserve_terms,
                checker=req.checker,
                threshold=req.threshold,
            )
        except (TranslationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/slides/{slide_number}.png")
    def get_slide(job_id: str, slide_number: int) -> FileResponse:
        path = _job_dir(jobs_dir, job_id) / f"slide_{slide_number:02d}.png"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Slide not found.")
        return FileResponse(path, media_type="image/png", filename=path.name)

    @app.get("/api/jobs/{job_id}/download.zip")
    def get_zip(job_id: str) -> FileResponse:
        path = _job_dir(jobs_dir, job_id) / "slides.zip"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="ZIP not found.")
        return FileResponse(path, media_type="application/zip", filename=f"slides-{job_id}.zip")

    @app.get("/api/jobs/{job_id}/batch.zip")
    def get_batch_zip(job_id: str) -> FileResponse:
        path = _job_dir(jobs_dir, job_id) / "batch.zip"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Batch ZIP not found.")
        return FileResponse(path, media_type="application/zip", filename=f"batch-{job_id}.zip")

    return app


def _job_dir(jobs_dir: Path, job_id: str) -> Path:
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    target = (jobs_dir / job_id).resolve()
    if not str(target).startswith(str(jobs_dir.resolve())) or not target.is_dir():
        raise HTTPException(status_code=404, detail="Job not found.")
    return target


app = create_app()


def run_server(host: str | None = None, port: int | None = None) -> None:
    uvicorn.run(
        app,
        host=host or os.environ.get("HOST", "0.0.0.0"),
        port=port or int(os.environ.get("PORT", "8000")),
        log_level="info",
    )
