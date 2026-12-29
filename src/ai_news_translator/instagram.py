"""Fetch slide images from a public Instagram post link, Graph API media ID, or image URLs."""

from __future__ import annotations

import html
import json
import os
import re
import shutil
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

    Tries public embed HTML first, then Playwright headless Chromium on the public post page
    (without logging in or bypassing any auth/bot gate). Falls back cleanly if Instagram blocks access.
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

    # 1. Fast path: plain HTTP public embed
    urls = _extract_public_embed_urls(shortcode)
    # 2. Browser path: render public post via headless Chromium and click through carousel slides
    if not urls:
        urls = _extract_carousel_urls_with_playwright(f"https://www.instagram.com/p/{shortcode}/")

    if not urls:
        raise InstagramFetchError(
            "Instagram did not serve public slide images for this link (it may require login, "
            "be private, or contain only videos). Upload the raw PNGs directly instead."
        )
    return fetch_from_image_urls(urls)


def _extract_public_embed_urls(shortcode: str) -> list[str]:
    embed_url = f"https://www.instagram.com/p/{shortcode}/embed/captioned/"
    req = urllib.request.Request(
        embed_url,
        headers={"User-Agent": USER_AGENT, "Accept": "text/html"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            page = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError:
        return []

    found: list[str] = []
    seen: set[str] = set()
    for raw in EMBED_IMG_RE.findall(page):
        cleaned = html.unescape(raw.replace("\\u0026", "&").replace("\\/", "/"))
        if cleaned not in seen and any(h in cleaned for h in ("cdninstagram", "fbcdn", "instagram")):
            seen.add(cleaned)
            found.append(cleaned)

    if not found:
        for regex in (EMBED_TAG_IMG_RE, OG_IMAGE_RE):
            for raw in regex.findall(page):
                cleaned = html.unescape(raw)
                if cleaned not in seen and cleaned.startswith("http"):
                    seen.add(cleaned)
                    found.append(cleaned)
            if found:
                break
    return found


def _extract_carousel_urls_with_playwright(post_url: str, max_slides: int = 20) -> list[str]:
    """Load a public Instagram post in headless Chromium and collect ordered carousel slide URLs."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return []

    chrome_path = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
    collected: list[str] = []
    seen: set[str] = set()

    with sync_playwright() as p:
        launch_kwargs: dict[str, object] = {"headless": True}
        if chrome_path:
            launch_kwargs["executable_path"] = chrome_path
        browser = p.chromium.launch(**launch_kwargs)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(post_url, wait_until="networkidle", timeout=30000)

            # Stop immediately if Instagram redirected to a mandatory login wall
            if "/accounts/login" in page.url:
                return []

            # Dismiss public "Sign up for Instagram" modal if present (without logging in)
            for selector in ('[aria-label="Close"]', 'svg[aria-label="Close"]'):
                btn = page.locator(selector).first
                if btn.count() > 0 and btn.is_visible():
                    try:
                        btn.click(timeout=2000)
                        page.wait_for_timeout(400)
                        break
                    except Exception:
                        pass

            def _grab_visible_slide_urls() -> None:
                # Extract main post carousel images (skip tiny avatars and below-the-fold "More posts" grid)
                urls: list[str] = page.evaluate(
                    """() => {
                        const root = document.querySelector('article') || document.querySelector('main') || document.body;
                        const imgs = Array.from(root.querySelectorAll('img'));
                        const out = [];
                        for (const img of imgs) {
                            const rect = img.getBoundingClientRect();
                            const src = img.currentSrc || img.src || '';
                            if (!src.startsWith('http')) continue;
                            if (rect.width < 260 || rect.height < 260) continue;
                            if (rect.top > 750) continue;
                            if (img.naturalWidth && img.naturalWidth < 320) continue;
                            out.push(src);
                        }
                        return out;
                    }"""
                )
                for u in urls:
                    if u not in seen:
                        seen.add(u)
                        collected.append(u)

            _grab_visible_slide_urls()

            for _ in range(max_slides - 1):
                next_btn = page.locator('[aria-label="Next"]').first
                if next_btn.count() == 0 or not next_btn.is_visible():
                    break
                try:
                    next_btn.click(timeout=2500)
                    page.wait_for_timeout(700)
                    _grab_visible_slide_urls()
                except Exception:
                    break
        finally:
            browser.close()

    return collected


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
