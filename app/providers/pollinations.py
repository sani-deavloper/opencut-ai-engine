"""Pollinations Classic API — keyless text-to-image FALLBACK only.

Verified facts (spec §3.1): GET https://image.pollinations.ai/prompt/{prompt}
returns JPEG bytes directly; total area capped at 768x768 (aspect ratio
preserved); one image at a time, >=45 s apart per IP, over-limit -> 402.
Images carry a small Pollinations logo — that is why this is the fallback,
never the primary.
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
