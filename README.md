# AI News Translator

Backend bot that takes in Instagram/social-media slideshow slides, extracts their text, translates them into one or many target languages, and reformats them into social-media-ready carousel PNGs (and optionally a translated `.pptx`).

## Pipeline

1. **Extract (`extractor.py`)**
   - **Numbered raw slide PNGs/JPGs** (`1.png`, `2.png`, `3.png`, ..., `10.png`) uploaded directly, inside a `.zip` folder, or passed as a local folder path — automatically sorted in natural numeric order
   - **PowerPoint decks** (`.pptx`) — parsed natively via XML with slide order preserved
   - **Text / Markdown** (`.md`, `.txt` separated by `---`) and structured `.json` decks
   - Image text extraction uses **Gemini Vision** (`GEMINI_API_KEY`), **OpenAI Vision** (`OPENAI_API_KEY`), or local `tesseract` OCR
2. **Translate (`translator.py`)**
   - Whole-deck translation for consistent terminology across slides
   - **Extract-once, translate-to-many** batch mode for scaling one deck across 20+ language pages without repeating OCR
   - Supports **Gemini** (`GEMINI_API_KEY`), **OpenAI** (`OPENAI_API_KEY`), and an offline **Demo** mode when no API key is set
3. **Reformat (`formatter.py`)**
   - Renders high-resolution social-media carousel PNGs with auto-wrapping and auto-shrinking typography (Latin + CJK fonts) so longer translations never overflow
   - Bundles single-language decks into `slides.zip` and multi-language batches into `batch.zip` (`es/slide_01.png`, `fr/slide_01.png`, `ja/slide_01.png`, ...)
4. **Instagram Fetcher (`instagram.py`)**
   - Supports authorized **Instagram Graph API** carousel downloads (`INSTAGRAM_ACCESS_TOKEN`) or ordered direct image URLs, with numbered PNG folders as the primary input when Instagram blocks unauthenticated scraping

## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `target_language` / `target_languages` | *(required)* | Desired output language(s) (e.g. `Spanish` or `Spanish,French,Japanese`) |
| `source_language` | `auto` | Input language, or `auto` to detect automatically |
| `platform` | `instagram_portrait` | `instagram_portrait` (`1080×1350`), `square` (`1080×1080`), `story` (`1080×1920`), or `landscape` (`1920×1080`) |
| `theme` | `dark_editorial` | `dark_editorial`, `light_clean`, or `bold_signal` |
| `tone` | `social_news` | `social_news`, `faithful`, `casual`, or `professional` |
| `brand_handle` | *(optional)* | Footer handle printed on each slide (e.g. `@ainewsdaily`) |
| `preserve_terms` | `[]` | Brand/AI terms kept untranslated (e.g. `OpenAI, LLM, Gemini`) |

## Run the Backend Server

```bash
PYTHONPATH=src python3 -m ai_news_translator
```

- Interactive test console: `GET /`
- Swagger API docs: `GET /docs`
- Single-language upload (numbered PNGs / ZIP / PPTX): `POST /api/translate/upload`
- Multi-language batch upload (extract once, render many): `POST /api/translate/batch`
- Instagram Graph API / ordered image URLs: `POST /api/translate/instagram`
- Structured JSON slides: `POST /api/translate/slides`

## Run via CLI

Translate a folder of numbered PNGs (`1.png`, `2.png`, `3.png`, ...) into multiple languages at once:

```bash
PYTHONPATH=src python3 -m ai_news_translator translate ./my_ig_slides/ \
  --to Spanish,French,Japanese \
  --from auto \
  --handle "@ainewsdaily" \
  --preserve "OpenAI,LLM,Gemini"
```

## Run Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
