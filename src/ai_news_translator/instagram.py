"""Fetch slide images from a public Instagram post link, Graph API media ID, or image URLs."""

from __future__ import annotations

import html
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ai_news_translator.ocr import IMAGE_EXTENSIONS

POST_URL_RE = re.compile(r"^https?://(?:www\.)?instagram\.com/(?:[^/]+/)?(?:p|reel|tv)/([A-Za-z0-9_-]+)")
EMBED_IMG_RE = re.compile(r'display_url\\?"\s*:\s*\\?"(https?:[^"\\]+)\\?"')
OG_IMAGE_RE = re.compile(r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']', re.IGNORECASE)
EMBED_TAG_IMG_RE = re.compile(r'<img[^>]+class=["\'][^"\']*EmbeddedMediaImage[^"\']*["\'][^>]+src=["\']([^"\']+)["\']', re.IGNORECASE)

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"


class InstagramFetchError(RuntimeError):
    """Raised when slide images cannot be fetched from an Instagram link."""


def parse_shortcode(url: str) -> str | None:
    match = POST_URL_RE.match(url.strip())
    return match.group(1) if match else None


def fetch_slides_from_link(url_or_media_id: str) -> list[tuple[str, bytes]]:
    """Fetch slide images from a public Instagram post URL (or Graph API media ID).

    Uses only publicly served embed/page metadata or the official Graph API when
    INSTAGRAM_ACCESS_TOKEN is set. Never attempts to bypass login walls or anti-bot checks.
    """
    value = url_or_media_id.strip()
    if not value:
        raise InstagramFetchError("Provide an Instagram post URL or Graph media ID.")

    shortcode = parse_shortcode(value)
    if shortcode is None:
        if value.isdigit():
            return fetch_from_graph_api(value)
        if value.startswith(("http://", "https://")):
            return fetch_from_image_urls([value])
        raise InstagramFetchError(f"Unrecognized Instagram link: {value}")

    urls = _extract_public_embed_urls(shortcode)
    if not urls:
        raise InstagramFetchError(
            "Instagram did not serve public slide images for this link (it may require login or be rate-limited). "
            "Download the slide PNGs (1.png, 2.png, ...) and upload them directly instead."
        )
    return fetch_from_image_urls(urls)


def _extract_public_embed_urls(shortcode: str) -> list[str]:
    """Read publicly served image URLs from Instagram's official embed endpoint."""
    embed_url = f"https://www.instagram.com/p/{shortcode}/embed/captioned/"
    req = urllib.request.Request(
        embed_url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            page = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise InstagramFetchError(
            f"Instagram returned HTTP {exc.code} for public embed (login required or rate-limited). "
            "Upload the raw slide PNGs directly instead."
        ) from exc
    except urllib.error.URLError as exc:
        raise InstagramFetchError(f"Could not reach Instagram: {exc}") from exc

    # Extract ordered carousel display_url entries if present in the public embed JSON
    found: list[str] = []
    seen: set[str] = set()

    for raw in EMBED_IMG_RE.findall(page):
        cleaned = html.unescape(raw.replace("\\u0026", "&").replace("\\/", "/"))
        if cleaned not in seen and "instagram" in cleaned or "cdninstagram" in cleaned or "fbcdn" in cleaned:
            if cleaned not in seen:
                seen.add(cleaned)
                found.append(cleaned)

    if not found:
        for regex in (EMBED_TAG_IMG_RE, OG_IMAGE_RE):
            for raw in regex.findall(page):
                cleaned = html.unescape(raw)
                if cleaned not in seen:
                    seen.add(cleaned)
                    found.append(cleaned)
            if found:
                break

    return found


def fetch_from_graph_api(media_id: str, access_token: str | None = None) -> list[tuple[str, bytes]]:
    """Fetch ordered carousel images via the official Instagram Graph API."""
    token = (access_token or os.environ.get("INSTAGRAM_ACCESS_TOKEN", "")).strip()
    if not token:
        raise InstagramFetchError("INSTAGRAM_ACCESS_TOKEN is not set for Graph API media IDs.")

    query = urllib.parse.urlencode(
        {"fields": "id,media_type,media_url,children{media_type,media_url}", "access_token": token}
    )
    req = urllib.request.Request(
        f"https://graph.instagram.com/{urllib.parse.quote(media_id)}?{query}",
        headers={"Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, json.JSONDecodeError) as exc:
        raise InstagramFetchError(f"Instagram Graph API request failed: {exc}") from exc

    urls = [
        c["media_url"]
        for c in data.get("children", {}).get("data", [])
        if c.get("media_type") == "IMAGE" and c.get("media_url")
    ]
    if not urls and data.get("media_type") == "IMAGE" and data.get("media_url"):
        urls = [data["media_url"]]
    if not urls:
        raise InstagramFetchError(f"No image slides found for media ID {media_id}.")
    return fetch_from_image_urls(urls)


def fetch_from_image_urls(image_urls: list[str]) -> list[tuple[str, bytes]]:
    """Download ordered image URLs as 1.png, 2.png, ..."""
    if not image_urls:
        raise InstagramFetchError("Provide at least one image URL.")

    slides: list[tuple[str, bytes]] = []
    for idx, raw_url in enumerate(image_urls, start=1):
        url = raw_url.strip()
        if not url.startswith(("http://", "https://")):
            raise InstagramFetchError(f"Invalid image URL at position {idx}: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                body = resp.read()
        except urllib.error.URLError as exc:
            raise InstagramFetchError(f"Failed to download slide {idx}: {exc}") from exc

        ext = ".jpg" if ("jpeg" in ctype or "jpg" in ctype) else (".webp" if "webp" in ctype else ".png")
        if ext == ".png":
            p_ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
            if p_ext in IMAGE_EXTENSIONS:
                ext = p_ext
        slides.append((f"{idx}{ext}", body))
    return slides
