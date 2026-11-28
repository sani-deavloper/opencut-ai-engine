"""Agnes AI provider (verified contract — see AI-ENGINE-SPEC.md §2).

- Images: POST {base}/images/generations, model agnes-image-2.5-flash,
  synchronous; response_format MUST live inside extra_body.
- Videos: POST {base}/videos, model agnes-video-2.5-flash; `seconds` is a
  STRING "4"-"12", `size` is exactly "720P", n=1. Poll
  GET {poll_url}?video_id=...&model_name=agnes-video-2.5-flash until
  status=completed; the result URL is the top-level `url`
  (fall back to `metadata.url`).
- Auth: Authorization: Bearer <AGNES_API_KEY> on every call. The key is
  read from the environment only — never hardcoded, never logged.
"""
import math
import time

import httpx

from .. import config


class AgnesError(Exception):
    """A provider call failed (carries a user-safe message)."""


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {config.AGNES_API_KEY}",
        "Content-Type": "application/json",
    }


def _client(client: httpx.Client | None) -> httpx.Client:
    return client or httpx.Client(timeout=config.HTTP_TIMEOUT_SECONDS)


# ---------------------------------------------------------------------------
# Image size mapping: {width, height} -> (tier, ratio)
# ---------------------------------------------------------------------------
SUPPORTED_RATIOS = {
    "1:1": 1.0,
    "3:4": 3 / 4,
    "4:3": 4 / 3,
    "16:9": 16 / 9,
    "9:16": 9 / 16,
    "2:3": 2 / 3,
    "3:2": 3 / 2,
    "21:9": 21 / 9,
}


def map_image_size(width: int | None, height: int | None) -> tuple[str, str]:
    """Nearest supported ratio + smallest tier covering the request.

    Defaults when width/height are absent: 1K, 16:9 (editor canvas).
    Tiers by max dimension: <=1024 -> 1K, <=2048 -> 2K, else 3K
    (never 4K by default — its free-tier rate limit is 1 RPM).
    """
    if not width or not height:
        return "1K", "16:9"
    target = width / height
    ratio = min(
        SUPPORTED_RATIOS,
        key=lambda name: abs(math.log(target / SUPPORTED_RATIOS[name])),
    )
    max_dim = max(width, height)
    if max_dim <= 1024:
        tier = "1K"
    elif max_dim <= 2048:
        tier = "2K"
    else:
        tier = "3K"
    return tier, ratio


# ---------------------------------------------------------------------------
# Images (synchronous)
# ---------------------------------------------------------------------------
def generate_image(
    prompt: str,
    width: int | None = None,
    height: int | None = None,
    client: httpx.Client | None = None,
) -> dict:
    """Generate one image. Returns {"url": ...} or {"b64_json": ...}.

    Retries once on HTTP 429, then raises AgnesError.
    """
    tier, ratio = map_image_size(width, height)
    payload = {
        "model": config.AGNES_IMAGE_MODEL,
        "prompt": prompt,
        "size": tier,
        "ratio": ratio,
        "extra_body": {"response_format": "url"},
    }
    own = client is None
    client = _client(client)
    try:
        for attempt in (1, 2):
            try:
                resp = client.post(
                    f"{config.AGNES_BASE_URL}/images/generations",
                    headers=_headers(),
                    json=payload,
                )
            except httpx.HTTPError as exc:
                raise AgnesError(f"Image provider unreachable: {exc}") from exc
            if resp.status_code == 429 and attempt == 1:
                time.sleep(config.IMAGE_RETRY_DELAY_SECONDS)
                continue
            if resp.status_code >= 400:
                raise AgnesError(
                    f"Image generation failed (HTTP {resp.status_code})."
                )
            try:
                data = resp.json().get("data") or []
                first = data[0] if data else {}
            except ValueError as exc:
                raise AgnesError("Image provider returned an unreadable response.") from exc
            if first.get("url"):
                return {"url": first["url"]}
            if first.get("b64_json"):
                return {"b64_json": first["b64_json"]}
            raise AgnesError("Image provider returned no image.")
    finally:
        if own:
            client.close()
    raise AgnesError("Image generation failed.")


# ---------------------------------------------------------------------------
# Videos (async tasks)
# ---------------------------------------------------------------------------
def build_video_payload(
    prompt: str,
    seconds: int,
    aspect_ratio: str,
    mode: str = "text",
    first_frame: str | None = None,
) -> dict:
    """The exact Agnes video-create payload (seconds as STRING, size 720P)."""
    payload = {
        "model": config.AGNES_VIDEO_MODEL,
        "mode": mode,
        "prompt": prompt,
        "size": "720P",
        "aspect_ratio": aspect_ratio,
        "seconds": str(seconds),
        "n": 1,
    }
    if mode == "keyframe":
        if not first_frame:
            raise AgnesError("Keyframe mode needs a first_frame URL.")
        payload["first_frame"] = first_frame
    return payload


def create_video(
    prompt: str,
    seconds: int,
    aspect_ratio: str,
    mode: str = "text",
    first_frame: str | None = None,
    client: httpx.Client | None = None,
) -> str:
    """Create a video task; returns the Agnes video_id to poll with."""
    payload = build_video_payload(prompt, seconds, aspect_ratio, mode, first_frame)
    own = client is None
    client = _client(client)
    try:
        try:
            resp = client.post(
                f"{config.AGNES_BASE_URL}/videos",
                headers=_headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise AgnesError(f"Video provider unreachable: {exc}") from exc
        if resp.status_code == 429:
            raise AgnesError(
                "AI is busy — the free video limit is one task per minute. "
                "Please try again in a minute."
            )
        if resp.status_code >= 400:
            raise AgnesError(f"Video creation failed (HTTP {resp.status_code}).")
        try:
            body = resp.json()
        except ValueError as exc:
            raise AgnesError("Video provider returned an unreadable response.") from exc
        video_id = body.get("video_id") or body.get("id") or body.get("task_id")
        if not video_id:
            raise AgnesError("Video provider returned no task id.")
        return str(video_id)
    finally:
        if own:
            client.close()


def poll_video(
    video_id: str,
    client: httpx.Client | None = None,
) -> dict:
    """One poll. Returns {"status": ..., "url": ..., "error": ...}.

    Status is normalised to Agnes's own words: completed / failed /
    anything else is treated as still-processing by the caller.
    """
    own = client is None
    client = _client(client)
    try:
        try:
            resp = client.get(
                config.AGNES_POLL_URL,
                headers=_headers(),
                params={
                    "video_id": video_id,
                    "model_name": config.AGNES_VIDEO_MODEL,
                },
            )
        except httpx.HTTPError as exc:
            raise AgnesError(f"Video status check unreachable: {exc}") from exc
        if resp.status_code >= 400:
            raise AgnesError(f"Video status check failed (HTTP {resp.status_code}).")
        try:
            body = resp.json()
        except ValueError as exc:
            raise AgnesError("Video provider returned an unreadable status.") from exc
        status = str(body.get("status") or "").lower()
        url = body.get("url")
        if not url and isinstance(body.get("metadata"), dict):
            url = body["metadata"].get("url")
        error = None
        if status == "failed":
            error = body.get("error") or body.get("message") or "Video generation failed."
            if isinstance(error, dict):
                error = error.get("message") or "Video generation failed."
        return {"status": status, "url": url, "error": error}
    finally:
        if own:
            client.close()
