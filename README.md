# AI News Translator

Backend bot to translate slideshows into other languages.

## Current Status

Initial Hello World HTTP backend server (Python 3.11+, standard library only).

## Run Server

```bash
PYTHONPATH=src python3 -m ai_news_translator
```

By default, the server listens on `0.0.0.0:8000` (configurable via `HOST` and `PORT`).

### Endpoints

- `GET /` — Interactive Hello World status & API test page
- `GET /health` — Health check JSON
- `GET /api/hello` — Hello World JSON response with UTC timestamp

## Run Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
