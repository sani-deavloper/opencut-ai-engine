"""Pollinations — keyless text-to-image FALLBACK, plus video generation
on the gen.pollinations.ai gateway (the video chain's last provider).

Verified facts (spec §3.1): GET https://image.pollinations.ai/prompt/{prompt}
returns JPEG bytes directly; total area capped at 768x768 (aspect ratio
preserved); one image at a time, >=45 s apart per IP, over-limit -> 402.
Images carry a small Pollinations logo — that is why this is the fallback,
never the primary.

Video (docs at pollinations-ai/pollinations: gen.pollinations.ai):
GET https://gen.pollinations.ai/video/{prompt} generates a video and
returns the MP4 directly. Query params: model (veo, seedance-pro,
seedance-2.0, wan, wan-fast, ltx-2, p-video, nova-reel), duration
(seconds), aspectRatio (16:9 etc.), image[0]/image[1] (reference frame
URLs for image-to-video), audio. The gen gateway requires an API key
(from enter.pollinations.ai), so the video step only activates when
POLLINATIONS_API_KEY is set on the engine.
"""
import random
import urllib.parse

import httpx

from .. import config


class PollinationsError(Exception):
    pass


def clamp_area(width: int | None, height: int | None) -> tuple[int, int]:
    """Clamp width/height so width*height <= 768*768, keeping the ratio."""
    w = width or 768
    h = height or 432
    area = w * h
    cap = 768 * 768
    if area <= cap:
        return w, h
    scale = (cap / area) ** 0.5
    return max(1, int(w * scale)), max(1, int(h * scale))


def build_url(prompt: str, width: int | None, height: int | None, seed: int | None = None) -> str:
    w, h = clamp_area(width, height)
    seed = seed if seed is not None else random.randint(1, 999_999)
    encoded = urllib.parse.quote(prompt, safe="")
    return (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={w}&height={h}&seed={seed}&safe=true"
    )


def fetch_image(
    prompt: str,
    width: int | None = None,
    height: int | None = None,
    client: httpx.Client | None = None,
) -> bytes:
    """Download one fallback image (JPEG bytes)."""
    url = build_url(prompt, width, height)
    own = client is None
    client = client or httpx.Client(timeout=config.HTTP_TIMEOUT_SECONDS, follow_redirects=True)
    try:
        try:
            resp = client.get(url)
        except httpx.HTTPError as exc:
            raise PollinationsError(f"Fallback image provider unreachable: {exc}") from exc
        if resp.status_code == 402:
            raise PollinationsError(
                "Fallback image provider is rate-limited (one image per ~45 s). "
                "Please try again shortly."
            )
        if resp.status_code >= 400:
            raise PollinationsError(
                f"Fallback image generation failed (HTTP {resp.status_code})."
            )
        if not resp.content:
            raise PollinationsError("Fallback image provider returned an empty image.")
        return resp.content
    finally:
        if own:
            client.close()


# ---------------------------------------------------------------------------
# Video (gen.pollinations.ai) — last step of the video fallback chain
# ---------------------------------------------------------------------------
GEN_BASE_URL = "https://gen.pollinations.ai"


def video_configured() -> bool:
    """The gen gateway needs an API key; without one the step is skipped."""
    return bool(config.POLLINATIONS_API_KEY)


def build_video_url(
    prompt: str,
    seconds: int,
    aspect_ratio: str | None,
    image_url: str | None = None,
) -> str:
    """The gen.pollinations.ai video URL for one generation."""
    params = {
        "model": config.POLLINATIONS_VIDEO_MODEL,
        "duration": str(seconds),
        "aspectRatio": aspect_ratio or "16:9",
    }
    if image_url:
        params["image[0]"] = image_url
    encoded = urllib.parse.quote(prompt, safe="")
    query = urllib.parse.urlencode(params)
    return f"{GEN_BASE_URL}/video/{encoded}?{query}"


def generate_video(
    prompt: str,
    seconds: int,
    aspect_ratio: str | None,
    image_url: str | None = None,
    client: httpx.Client | None = None,
) -> bytes:
    """Generate one video and return its MP4 bytes.

    The GET itself performs the generation, so it can take minutes —
    the client timeout is the generous POLLINATIONS_VIDEO_TIMEOUT.
    Raises PollinationsError with the provider's own error text.
    """
    if not config.POLLINATIONS_API_KEY:
        raise PollinationsError(
            "Pollinations video is not configured on this engine: "
            "POLLINATIONS_API_KEY is not set."
        )
    url = build_video_url(prompt, seconds, aspect_ratio, image_url)
    own = client is None
    client = client or httpx.Client(
        timeout=config.POLLINATIONS_VIDEO_TIMEOUT_SECONDS, follow_redirects=True
    )
    try:
        try:
            resp = client.get(
                url,
                headers={"Authorization": f"Bearer {config.POLLINATIONS_API_KEY}"},
            )
        except httpx.HTTPError as exc:
            raise PollinationsError(f"Pollinations video unreachable: {exc}") from exc
        content_type = (resp.headers.get("content-type") or "").lower()
        if resp.status_code >= 400 or "json" in content_type:
            detail = ""
            try:
                body = resp.json()
                if isinstance(body, dict):
                    error = body.get("error")
                    if isinstance(error, dict):
                        detail = str(error.get("message") or "")
                    elif isinstance(error, str):
                        detail = error
                    if not detail:
                        detail = str(body.get("message") or body.get("detail") or "")
            except ValueError:
                detail = ""
            suffix = f": {detail.strip()[:240]}" if detail.strip() else ""
            raise PollinationsError(
                f"Pollinations video failed (HTTP {resp.status_code}){suffix}"
            )
        if not resp.content:
            raise PollinationsError("Pollinations returned an empty video.")
        return resp.content
    finally:
        if own:
            client.close()
