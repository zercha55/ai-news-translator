"""Instagram carousel media fetcher for authorized Graph API posts and direct image URLs."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from ai_news_translator.extractor import IMAGE_EXTENSIONS

INSTAGRAM_POST_URL_RE = re.compile(
    r"^https?://(?:www\.)?instagram\.com/(?:p|reel|tv)/([A-Za-z0-9_-]+)"
)


class InstagramFetchError(RuntimeError):
    """Raised when carousel images cannot be downloaded from Instagram."""


def parse_instagram_shortcode(url_or_id: str) -> str | None:
    """Extract the post shortcode from an Instagram post URL, if present."""
    match = INSTAGRAM_POST_URL_RE.match(url_or_id.strip())
    return match.group(1) if match else None


def fetch_carousel_from_graph_api(
    media_id: str,
    access_token: str | None = None,
) -> list[tuple[str, bytes]]:
    """Fetch ordered carousel slide images for an Instagram Graph API media ID.

    Requires an Instagram Graph API access token (via argument or
    INSTAGRAM_ACCESS_TOKEN) authorized for the owning Business/Creator account.
    """
    token = (access_token or os.environ.get("INSTAGRAM_ACCESS_TOKEN", "")).strip()
    if not token:
        raise InstagramFetchError(
            "INSTAGRAM_ACCESS_TOKEN is not set. Instagram blocks unauthenticated "
            "carousel downloads—either configure an authorized Instagram Graph API "
            "token or upload the raw numbered PNGs (1.png, 2.png, 3.png, ...)."
        )

    query = urllib.parse.urlencode(
        {
            "fields": "id,media_type,media_url,children{id,media_type,media_url}",
            "access_token": token,
        }
    )
    url = f"https://graph.instagram.com/{urllib.parse.quote(media_id)}?{query}"
    data = _fetch_json(url)

    media_urls: list[str] = []
    children = data.get("children", {}).get("data", [])
    if children:
        for child in children:
            if child.get("media_type") == "IMAGE" and child.get("media_url"):
                media_urls.append(child["media_url"])
    elif data.get("media_type") == "IMAGE" and data.get("media_url"):
        media_urls.append(data["media_url"])

    if not media_urls:
        raise InstagramFetchError(
            f"No downloadable IMAGE slides were found for Instagram media ID '{media_id}'."
        )

    return fetch_slide_images_from_urls(media_urls)


def fetch_slide_images_from_urls(image_urls: list[str]) -> list[tuple[str, bytes]]:
    """Download ordered slide images from direct HTTP(S) image URLs as 1.png, 2.png, ..."""
    if not image_urls:
        raise InstagramFetchError("Provide at least one slide image URL.")

    slides: list[tuple[str, bytes]] = []
    for idx, raw_url in enumerate(image_urls, start=1):
        url = raw_url.strip()
        if not url.startswith(("http://", "https://")):
            raise InstagramFetchError(f"Invalid image URL at position {idx}: {url}")
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "ai-news-translator/0.2"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                content_type = (resp.headers.get("Content-Type") or "").lower()
                body = resp.read()
        except urllib.error.URLError as exc:
            raise InstagramFetchError(f"Failed to download slide {idx} ({url}): {exc}") from exc

        ext = _extension_from_url_or_mime(url, content_type)
        slides.append((f"{idx}{ext}", body))
    return slides


def _extension_from_url_or_mime(url: str, content_type: str) -> str:
    if "jpeg" in content_type or "jpg" in content_type:
        return ".jpg"
    if "webp" in content_type:
        return ".webp"
    if "png" in content_type:
        return ".png"
    path_ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
    return path_ext if path_ext in IMAGE_EXTENSIONS else ".png"


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise InstagramFetchError(
            f"Instagram Graph API returned HTTP {exc.code}. Check your media ID and token permissions."
        ) from exc
    except urllib.error.URLError as exc:
        raise InstagramFetchError(f"Instagram Graph API request failed: {exc}") from exc
