# AI News Translator

100% free backend that takes Instagram slide images (or a public Instagram link), detects text & fonts directly from the pixels, translates into one or many languages, and replaces the text right on the original images.

## Stack (100% Free, Zero API Keys)

- **OCR:** Local Tesseract TSV (`tesseract-ocr`) — parallel across slides
- **Font matching:** NumPy visual glyph IoU + aspect ratio + ink weight + cap-height & tracking calibration
- **Translation:** Batched free Google Translate with offline Argos Translate fallback
- **Rendering:** Vectorized NumPy + C-level Pillow gradient erase and in-place rendering

## Usage

**CLI (folder of numbered PNGs, files, `.zip`, or Instagram URL):**

```bash
PYTHONPATH=src python3 -m ai_news_translator translate ./slides_folder/ --to Spanish,French --from auto
PYTHONPATH=src python3 -m ai_news_translator translate https://www.instagram.com/p/SHORTCODE/ --to Spanish
```

**Backend API server:**

```bash
PYTHONPATH=src python3 -m ai_news_translator serve
```

- `POST /api/translate/images` — upload numbered PNGs (`1.png`, `2.png`, ...) or `.zip`
- `POST /api/translate/link` — pass an Instagram post URL or direct image URLs
- `GET /docs` — Swagger API docs

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
