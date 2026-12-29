"""Minimal HTTP backend server for AI News Translator."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from ai_news_translator import __version__


def get_greeting() -> str:
    """Return the startup Hello World message."""
    return "Hello, world! AI News Translator bot is ready."


def build_health_payload() -> dict[str, str]:
    """Build the JSON payload for GET /health."""
    return {
        "status": "ok",
        "service": "ai-news-translator",
        "version": __version__,
    }


def build_hello_payload() -> dict[str, str]:
    """Build the JSON payload for GET /api/hello."""
    return {
        "message": get_greeting(),
        "service": "ai-news-translator",
        "version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def render_index_html() -> str:
    """Render a minimal mobile-friendly test page for the backend server."""
    greeting = get_greeting()
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AI News Translator — Backend Server</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      min-height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
    }}
    .card {{
      width: 100%;
      max-width: 520px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 24px;
      box-shadow: 0 20px 45px rgba(0, 0, 0, 0.35);
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      font-weight: 600;
      color: #bbf7d0;
      background: rgba(34, 197, 94, 0.14);
      border: 1px solid rgba(34, 197, 94, 0.35);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 14px;
    }}
    .dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--ok);
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 24px;
      line-height: 1.2;
    }}
    p {{
      margin: 0 0 18px;
      color: var(--muted);
      line-height: 1.5;
    }}
    .greeting {{
      background: rgba(56, 189, 248, 0.1);
      border: 1px solid rgba(56, 189, 248, 0.25);
      border-radius: 10px;
      padding: 12px 14px;
      margin-bottom: 18px;
      font-weight: 500;
    }}
    .actions {{
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-bottom: 16px;
    }}
    button {{
      appearance: none;
      border: none;
      border-radius: 10px;
      padding: 10px 16px;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      background: var(--accent);
      color: #082f49;
    }}
    button.secondary {{
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
    }}
    pre {{
      margin: 0;
      background: #020617;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      font-size: 12px;
      overflow-x: auto;
      color: #e2e8f0;
      min-height: 88px;
    }}
    .endpoints {{
      margin-top: 16px;
      font-size: 13px;
      color: var(--muted);
    }}
    code {{
      color: #e2e8f0;
      background: rgba(148, 163, 184, 0.15);
      padding: 2px 6px;
      border-radius: 6px;
    }}
  </style>
</head>
<body>
  <main class="card">
    <div class="badge"><span class="dot"></span>Backend Running</div>
    <h1>AI News Translator</h1>
    <p>Hello World backend server for the slideshow translation bot.</p>
    <div class="greeting">{greeting}</div>
    <div class="actions">
      <button id="ping-hello" type="button">Test /api/hello</button>
      <button id="ping-health" class="secondary" type="button">Check /health</button>
    </div>
    <pre id="output">Tap a button above to test a live backend endpoint.</pre>
    <div class="endpoints">
      Endpoints: <code>GET /</code> · <code>GET /health</code> · <code>GET /api/hello</code>
    </div>
  </main>
  <script>
    const output = document.getElementById("output");
    async function hit(path) {{
      output.textContent = "Calling " + path + "...";
      try {{
        const res = await fetch(path);
        const data = await res.json();
        output.textContent = res.status + " " + res.statusText + "\\n" + JSON.stringify(data, null, 2);
      }} catch (err) {{
        output.textContent = "Request failed: " + err;
      }}
    }}
    document.getElementById("ping-hello").addEventListener("click", () => hit("/api/hello"));
    document.getElementById("ping-health").addEventListener("click", () => hit("/health"));
  </script>
</body>
</html>
"""


class TranslatorRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the Hello World backend server."""

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler convention)
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_html(render_index_html())
        elif path == "/health":
            self._send_json(build_health_payload())
        elif path == "/api/hello":
            self._send_json(build_hello_payload())
        else:
            self._send_json({"error": "Not found", "path": path}, status=HTTPStatus.NOT_FOUND)


def create_server(host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    """Create the configured HTTP server instance."""
    resolved_host = host if host is not None else os.environ.get("HOST", "0.0.0.0")
    resolved_port = port if port is not None else int(os.environ.get("PORT", "8000"))
    return ThreadingHTTPServer((resolved_host, resolved_port), TranslatorRequestHandler)


def run_server(host: str | None = None, port: int | None = None) -> None:
    """Start the HTTP server and listen until interrupted."""
    server = create_server(host=host, port=port)
    bound_host, bound_port = server.server_address[:2]
    print(f"{get_greeting()} Listening on http://{bound_host}:{bound_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
