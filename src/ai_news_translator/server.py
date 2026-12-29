"""FastAPI backend server for AI News Translator."""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from ai_news_translator import __version__
from ai_news_translator.extractor import ExtractionError
from ai_news_translator.instagram import (
    InstagramFetchError,
    fetch_carousel_from_graph_api,
    fetch_slide_images_from_urls,
)
from ai_news_translator.models import (
    BatchPipelineResult,
    InstagramTranslateRequest,
    PipelineResult,
    PlatformPreset,
    ThemePreset,
    TonePreset,
    TranslateSlidesRequest,
    TranslationParams,
)
from ai_news_translator.pipeline import (
    DEFAULT_JOBS_DIR,
    run_batch_upload_pipeline,
    run_slide_pipeline,
    run_upload_pipeline,
)
from ai_news_translator.translator import TranslationError, active_provider_name

JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{12}$")


def get_greeting() -> str:
    """Return the startup Hello World message."""
    return "Hello, world! AI News Translator bot is ready."


def build_health_payload() -> dict[str, str]:
    """Build the JSON payload for GET /health."""
    return {
        "status": "ok",
        "service": "ai-news-translator",
        "version": __version__,
        "translator": active_provider_name(),
    }


def build_hello_payload() -> dict[str, str]:
    """Build the JSON payload for GET /api/hello."""
    return {
        "message": get_greeting(),
        "service": "ai-news-translator",
        "version": __version__,
        "translator": active_provider_name(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def render_index_html() -> str:
    """Render a mobile-friendly test console for the slideshow translation backend."""
    provider = active_provider_name()
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AI News Translator — Slideshow Backend</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0b1120;
      --card: #162038;
      --border: #2a3a5c;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      padding: 20px 16px 48px;
    }}
    .wrap {{ max-width: 780px; margin: 0 auto; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 20px;
      margin-bottom: 18px;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      font-weight: 600;
      color: #bbf7d0;
      background: rgba(34, 197, 94, 0.14);
      border: 1px solid rgba(34, 197, 94, 0.35);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }}
    .dot {{ width: 8px; height: 8px; border-radius: 50%; background: var(--ok); }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    p.sub {{ margin: 0; color: var(--muted); font-size: 14px; line-height: 1.5; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin-top: 14px;
    }}
    label {{ display: block; font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 5px; }}
    input, select, textarea {{
      width: 100%;
      background: #0b1326;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 10px 12px;
      font-size: 14px;
      font-family: inherit;
    }}
    textarea {{ min-height: 120px; resize: vertical; }}
    .actions {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 16px; }}
    button, a.btn {{
      appearance: none;
      text-decoration: none;
      border: none;
      border-radius: 10px;
      padding: 11px 16px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      background: var(--accent);
      color: #082f49;
      display: inline-block;
    }}
    button.secondary, a.btn.secondary {{
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
    }}
    .status {{
      margin-top: 14px;
      font-size: 13px;
      color: var(--muted);
    }}
    .slides-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-top: 14px;
    }}
    .slide-card {{
      background: #0b1326;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
    }}
    .slide-card img {{ width: 100%; display: block; }}
    .slide-meta {{ padding: 10px 12px; font-size: 12px; color: var(--muted); }}
    code {{ color: #bae6fd; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="badge"><span class="dot"></span>Backend Active · Translator: {provider}</div>
      <h1>AI News Translator</h1>
      <p class="sub">Extract slideshow text, translate into your target language, and reformat into social-media carousel PNGs (or translated PPTX).</p>
    </div>

    <form id="translator-form" class="card">
      <div class="grid">
        <div>
          <label for="source_language">Input Language</label>
          <input id="source_language" name="source_language" value="auto" placeholder="auto, English, en..." />
        </div>
        <div>
          <label for="target_language">Target Language *</label>
          <input id="target_language" name="target_language" value="Spanish" required placeholder="Spanish, Japanese, French..." />
        </div>
        <div>
          <label for="platform">Social Format</label>
          <select id="platform" name="platform">
            <option value="instagram_portrait" selected>Instagram / LinkedIn 4:5 (1080×1350)</option>
            <option value="square">Square 1:1 (1080×1080)</option>
            <option value="story">Story / Reels 9:16 (1080×1920)</option>
            <option value="landscape">Landscape 16:9 (1920×1080)</option>
          </select>
        </div>
        <div>
          <label for="theme">Visual Theme</label>
          <select id="theme" name="theme">
            <option value="dark_editorial" selected>Dark Editorial</option>
            <option value="light_clean">Light Clean</option>
            <option value="bold_signal">Bold Signal</option>
          </select>
        </div>
        <div>
          <label for="tone">Tone</label>
          <select id="tone" name="tone">
            <option value="social_news" selected>Social News (punchy)</option>
            <option value="faithful">Faithful</option>
            <option value="casual">Casual</option>
            <option value="professional">Professional</option>
          </select>
        </div>
        <div>
          <label for="brand_handle">Brand Handle (optional)</label>
          <input id="brand_handle" name="brand_handle" placeholder="@ainewsdaily" />
        </div>
      </div>

      <div style="margin-top: 12px;">
        <label for="preserve_terms">Terms to Keep Untranslated (comma-separated)</label>
        <input id="preserve_terms" name="preserve_terms" value="OpenAI, Gemini, LLM, AGI" />
      </div>

      <div style="margin-top: 12px;">
        <label for="files">Upload Slideshow (numbered PNG/JPG slides like 1.png, 2.png, 3.png, a .zip folder, .pptx, .md, or .json)</label>
        <input id="files" name="files" type="file" multiple accept=".png,.jpg,.jpeg,.webp,.zip,.pptx,.md,.txt,.json" />
      </div>

      <div class="actions">
        <button type="submit">Translate Uploaded Slides</button>
        <button type="button" id="run-sample" class="secondary">Try Sample AI News Deck</button>
        <a class="btn secondary" href="/docs">Open API Docs</a>
      </div>
      <div id="status" class="status">Ready. Upload a deck or tap "Try Sample AI News Deck".</div>
    </form>

    <div id="results" class="card" style="display: none;">
      <div style="display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap;">
        <strong id="results-title">Reformatted Slides</strong>
        <div id="downloads" class="actions" style="margin-top: 0;"></div>
      </div>
      <div id="slides-grid" class="slides-grid"></div>
    </div>
  </div>

  <script>
    const statusEl = document.getElementById("status");
    const resultsEl = document.getElementById("results");
    const slidesGrid = document.getElementById("slides-grid");
    const downloadsEl = document.getElementById("downloads");
    const resultsTitle = document.getElementById("results-title");

    function renderResult(data) {{
      resultsEl.style.display = "block";
      resultsTitle.textContent = `${{data.slide_count}} slides · ${{data.target_language}} (${{data.dimensions[0]}}×${{data.dimensions[1]}}) · via ${{data.translator_used}}`;
      downloadsEl.innerHTML = `<a class="btn" href="${{data.zip_download_url}}">Download Carousel ZIP</a>`
        + (data.pptx_download_url ? `<a class="btn secondary" href="${{data.pptx_download_url}}">Download Translated PPTX</a>` : "");
      slidesGrid.innerHTML = data.slides.map(s => `
        <div class="slide-card">
          <img src="${{s.image_url}}" alt="Slide ${{s.index}}" />
          <div class="slide-meta">
            <strong>Slide ${{s.index}}</strong><br/>
            ${{s.translated.headline}}
          </div>
        </div>
      `).join("");
    }}

    document.getElementById("translator-form").addEventListener("submit", async (e) => {{
      e.preventDefault();
      const fileInput = document.getElementById("files");
      if (!fileInput.files.length) {{
        statusEl.textContent = "Select a slideshow file first, or click 'Try Sample AI News Deck'.";
        return;
      }}
      statusEl.textContent = "Extracting, translating, and reformatting slides...";
      const formData = new FormData(e.target);
      try {{
        const res = await fetch("/api/translate/upload", {{ method: "POST", body: formData }});
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Translation failed");
        statusEl.textContent = `Done! Job ${{data.job_id}} complete.`;
        renderResult(data);
      }} catch (err) {{
        statusEl.textContent = "Error: " + err.message;
      }}
    }});

    document.getElementById("run-sample").addEventListener("click", async () => {{
      statusEl.textContent = "Running sample AI News deck through pipeline...";
      const payload = {{
        source_language: document.getElementById("source_language").value || "auto",
        target_language: document.getElementById("target_language").value || "Spanish",
        platform: document.getElementById("platform").value,
        theme: document.getElementById("theme").value,
        tone: document.getElementById("tone").value,
        brand_handle: document.getElementById("brand_handle").value || "@ainewsdaily",
        preserve_terms: (document.getElementById("preserve_terms").value || "").split(",").map(s => s.trim()).filter(Boolean),
        slides: [
          {{
            index: 1,
            headline: "Breaking AI News",
            body_lines: ["New open-weight LLM cuts inference cost in half for developers."]
          }},
          {{
            index: 2,
            headline: "What Changed",
            body_lines: ["Faster reasoning across long documents", "Lower cost per million tokens", "Available today via API"]
          }},
          {{
            index: 3,
            headline: "Why It Matters",
            body_lines: ["Small teams can now ship real-time multilingual bots", "Follow for daily AI updates"]
          }}
        ]
      }};
      try {{
        const res = await fetch("/api/translate/slides", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(payload)
        }});
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Sample run failed");
        statusEl.textContent = `Sample complete! Job ${{data.job_id}} rendered.`;
        renderResult(data);
      }} catch (err) {{
        statusEl.textContent = "Error: " + err.message;
      }}
    }});
  </script>
</body>
</html>
"""


def create_app(jobs_dir: Path = DEFAULT_JOBS_DIR) -> FastAPI:
    """Create and configure the FastAPI backend application."""
    app = FastAPI(
        title="AI News Translator API",
        description="Backend bot to extract, translate, and reformat slideshows for social media.",
        version=__version__,
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(render_index_html())

    @app.get("/health")
    def health() -> dict[str, str]:
        return build_health_payload()

    @app.get("/api/hello")
    def hello() -> dict[str, str]:
        return build_hello_payload()

    @app.get("/api/options")
    def options() -> dict[str, object]:
        return {
            "active_translator": active_provider_name(),
            "platforms": [
                {"id": p.value, "width": p.dimensions[0], "height": p.dimensions[1]}
                for p in PlatformPreset
            ],
            "themes": [t.value for t in ThemePreset],
            "tones": [t.value for t in TonePreset],
        }

    @app.post("/api/translate/slides", response_model=PipelineResult)
    def translate_slides(request: TranslateSlidesRequest) -> PipelineResult:
        try:
            params = TranslationParams(**request.model_dump(exclude={"slides"}))
            return run_slide_pipeline(request.slides, params, jobs_dir=jobs_dir)
        except (ExtractionError, TranslationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/translate/upload", response_model=PipelineResult)
    async def translate_upload(
        files: list[UploadFile] = File(...),
        target_language: str = Form(...),
        source_language: str = Form("auto"),
        platform: PlatformPreset = Form(PlatformPreset.INSTAGRAM_PORTRAIT),
        theme: ThemePreset = Form(ThemePreset.DARK_EDITORIAL),
        tone: TonePreset = Form(TonePreset.SOCIAL_NEWS),
        brand_handle: str | None = Form(None),
        preserve_terms: str = Form(""),
        output_format: str = Form("both"),
        translator_provider: str = Form("auto"),
    ) -> PipelineResult:
        uploaded: list[tuple[str, bytes]] = []
        for upload in files:
            content = await upload.read()
            uploaded.append((upload.filename or "slide.bin", content))

        try:
            params = TranslationParams(
                target_language=target_language,
                source_language=source_language,
                platform=platform,
                theme=theme,
                tone=tone,
                brand_handle=brand_handle.strip() if brand_handle and brand_handle.strip() else None,
                preserve_terms=preserve_terms,
                output_format=output_format,  # type: ignore[arg-type]
                translator_provider=translator_provider,  # type: ignore[arg-type]
            )
            return run_upload_pipeline(uploaded, params, jobs_dir=jobs_dir)
        except (ExtractionError, TranslationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/translate/batch", response_model=BatchPipelineResult)
    async def translate_batch(
        files: list[UploadFile] = File(...),
        target_languages: str = Form(
            ...,
            description="Comma-separated list of target languages (e.g. 'Spanish,French,Japanese').",
        ),
        source_language: str = Form("auto"),
        platform: PlatformPreset = Form(PlatformPreset.INSTAGRAM_PORTRAIT),
        theme: ThemePreset = Form(ThemePreset.DARK_EDITORIAL),
        tone: TonePreset = Form(TonePreset.SOCIAL_NEWS),
        brand_handle: str | None = Form(None),
        preserve_terms: str = Form(""),
        translator_provider: str = Form("auto"),
    ) -> BatchPipelineResult:
        languages = [lang.strip() for lang in target_languages.split(",") if lang.strip()]
        if not languages:
            raise HTTPException(status_code=400, detail="Provide at least one target language.")

        uploaded: list[tuple[str, bytes]] = []
        for upload in files:
            content = await upload.read()
            uploaded.append((upload.filename or "slide.bin", content))

        try:
            base_params = TranslationParams(
                target_language=languages[0],
                source_language=source_language,
                platform=platform,
                theme=theme,
                tone=tone,
                brand_handle=brand_handle.strip() if brand_handle and brand_handle.strip() else None,
                preserve_terms=preserve_terms,
                output_format="png_zip",
                translator_provider=translator_provider,  # type: ignore[arg-type]
            )
            return run_batch_upload_pipeline(uploaded, languages, base_params, jobs_dir=jobs_dir)
        except (ExtractionError, TranslationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/translate/instagram", response_model=BatchPipelineResult)
    def translate_instagram(request: InstagramTranslateRequest) -> BatchPipelineResult:
        try:
            if request.media_id:
                images = fetch_carousel_from_graph_api(request.media_id)
            elif request.image_urls:
                images = fetch_slide_images_from_urls(request.image_urls)
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Provide either 'media_id' (with INSTAGRAM_ACCESS_TOKEN) or ordered 'image_urls'.",
                )

            base_params = TranslationParams(
                target_language=request.target_languages[0],
                source_language=request.source_language,
                platform=request.platform,
                theme=request.theme,
                tone=request.tone,
                brand_handle=request.brand_handle,
                preserve_terms=request.preserve_terms,
                output_format="png_zip",
                translator_provider=request.translator_provider,
            )
            return run_batch_upload_pipeline(
                images,
                request.target_languages,
                base_params,
                jobs_dir=jobs_dir,
            )
        except (InstagramFetchError, ExtractionError, TranslationError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/slides/{slide_number}.png")
    def get_slide_image(job_id: str, slide_number: int) -> FileResponse:
        job_dir = _resolve_job_dir(jobs_dir, job_id)
        file_path = job_dir / f"slide_{slide_number:02d}.png"
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail="Slide image not found.")
        return FileResponse(file_path, media_type="image/png", filename=file_path.name)

    @app.get("/api/jobs/{job_id}/download.zip")
    def download_zip(job_id: str) -> FileResponse:
        job_dir = _resolve_job_dir(jobs_dir, job_id)
        zip_path = job_dir / "slides.zip"
        if not zip_path.is_file():
            raise HTTPException(status_code=404, detail="Carousel ZIP archive not found.")
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=f"ai-news-translator-{job_id}.zip",
        )

    @app.get("/api/jobs/{job_id}/batch.zip")
    def download_batch_zip(job_id: str) -> FileResponse:
        job_dir = _resolve_job_dir(jobs_dir, job_id)
        zip_path = job_dir / "batch.zip"
        if not zip_path.is_file():
            raise HTTPException(status_code=404, detail="Batch ZIP archive not found.")
        return FileResponse(
            zip_path,
            media_type="application/zip",
            filename=f"ai-news-translator-batch-{job_id}.zip",
        )

    @app.get("/api/jobs/{job_id}/translated.pptx")
    def download_pptx(job_id: str) -> FileResponse:
        job_dir = _resolve_job_dir(jobs_dir, job_id)
        pptx_path = job_dir / "translated.pptx"
        if not pptx_path.is_file():
            raise HTTPException(status_code=404, detail="Translated PPTX not available for this job.")
        return FileResponse(
            pptx_path,
            media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            filename=f"ai-news-translator-{job_id}.pptx",
        )

    return app


def _resolve_job_dir(jobs_dir: Path, job_id: str) -> Path:
    if not JOB_ID_PATTERN.match(job_id):
        raise HTTPException(status_code=400, detail="Invalid job ID.")
    target = (jobs_dir / job_id).resolve()
    base = jobs_dir.resolve()
    if not str(target).startswith(str(base)) or not target.is_dir():
        raise HTTPException(status_code=404, detail="Job not found.")
    return target


app = create_app()


def run_server(host: str | None = None, port: int | None = None) -> None:
    """Start the FastAPI backend server via Uvicorn."""
    resolved_host = host if host is not None else os.environ.get("HOST", "0.0.0.0")
    resolved_port = port if port is not None else int(os.environ.get("PORT", "8000"))
    print(f"{get_greeting()} Listening on http://{resolved_host}:{resolved_port}", flush=True)
    uvicorn.run(app, host=resolved_host, port=resolved_port, log_level="info")
