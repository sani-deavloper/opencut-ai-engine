"""Google Gemini provider — AI Edit (image editing), AI plan (text),
and Veo video generation (the video fallback chain's second provider).

Verified against Google's official Gemini API image-generation docs
(ai.google.dev/gemini-api/docs/image-generation):

- POST https://generativelanguage.googleapis.com/v1beta/models/
  gemini-2.5-flash-image:generateContent
- Auth: `x-goog-api-key: <GEMINI_API_KEY>` header (the key lives in the
  environment only — never hardcoded, never logged).
- Request JSON: {"contents": [{"parts": [
    {"inlineData": {"mimeType": ..., "data": <base64 image>}},
    {"text": <edit instruction>}]}],
  "generationConfig": {"responseModalities": ["IMAGE"]}}
- Response JSON: candidates[0].content.parts[] — the edited image is the
  part carrying `inlineData` ({mimeType, data: <base64>}). Text parts may
  also be present and are ignored.

GEMINI_API_KEY is OPTIONAL for the engine: when it is unset the /ai-edit
route answers 503 so the editor can show its honest "owner setup
pending" state. Nothing here fakes a result.
"""
import base64

import httpx

from .. import config

GEMINI_MODEL = "gemini-2.5-flash-image"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)

# Text model for AI Auto Edit planning (same generateContent surface,
# JSON-mode response — verified in Google's structured-output docs).
GEMINI_TEXT_MODEL = "gemini-2.5-flash"
GEMINI_TEXT_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_TEXT_MODEL}:generateContent"
)


class GeminiError(Exception):
    """A Gemini call failed (carries a user-safe message)."""


class GeminiNotConfigured(GeminiError):
    """GEMINI_API_KEY is not set on this engine."""


def is_configured() -> bool:
    return bool(config.GEMINI_API_KEY)


def _client(client: httpx.Client | None) -> httpx.Client:
    return client or httpx.Client(timeout=config.HTTP_TIMEOUT_SECONDS)


def build_edit_payload(image_bytes: bytes, mime_type: str, instruction: str) -> dict:
    """The exact generateContent request body for an image edit."""
    return {
        "contents": [
            {
                "parts": [
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": base64.b64encode(image_bytes).decode("ascii"),
                        }
                    },
                    {"text": instruction},
                ]
            }
        ],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }


def extract_image(payload: dict) -> tuple[bytes, str] | None:
    """Pull the first inline-image part out of a generateContent response.

    Accepts both the documented camelCase (`inlineData`/`mimeType`) and
    snake_case spellings. Returns (bytes, mime_type) or None.
    """
    try:
        candidates = payload.get("candidates") or []
        for candidate in candidates:
            content = candidate.get("content") or {}
            for part in content.get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data") or {}
                data = inline.get("data")
                if not data:
                    continue
                try:
                    raw = base64.b64decode(data)
                except ValueError:
                    continue
                if raw:
                    mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                    return raw, mime
    except AttributeError:
        return None
    return None


def edit_image(
    image_bytes: bytes,
    mime_type: str,
    instruction: str,
    client: httpx.Client | None = None,
) -> tuple[bytes, str]:
    """Edit an image with Gemini. Returns (edited_bytes, mime_type).

    Raises GeminiNotConfigured when no key is set, GeminiError on any
    provider failure or an image-less response.
    """
    if not config.GEMINI_API_KEY:
        raise GeminiNotConfigured(
            "AI Edit is not configured on this engine: GEMINI_API_KEY is not set."
        )
    payload = build_edit_payload(image_bytes, mime_type, instruction)
    http = _client(client)
    try:
        resp = http.post(
            GEMINI_URL,
            json=payload,
            headers={
                "x-goog-api-key": config.GEMINI_API_KEY,
                "Content-Type": "application/json",
            },
        )
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not reach the Gemini API: {exc}") from exc
    if resp.status_code != 200:
        detail = ""
        try:
            detail = (resp.json().get("error") or {}).get("message", "")
        except ValueError:
            detail = ""
        raise GeminiError(
            f"Gemini API error (HTTP {resp.status_code}){': ' + detail if detail else ''}."
        )
    try:
        body = resp.json()
    except ValueError as exc:
        raise GeminiError("Gemini API returned an unreadable response.") from exc
    found = extract_image(body)
    if found is None:
        raise GeminiError("Gemini returned no edited image. Try a different instruction.")
    return found


def build_plan_payload(system_instruction: str, user_content: str) -> dict:
    """The exact generateContent request body for an edit-plan call."""
    return {
        "systemInstruction": {"parts": [{"text": system_instruction}]},
        "contents": [{"parts": [{"text": user_content}]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }


def extract_text(payload: dict) -> str | None:
    """Concatenate the text parts of the first candidate, if any."""
    try:
        candidates = payload.get("candidates") or []
        for candidate in candidates:
            content = candidate.get("content") or {}
            texts = [
                part.get("text")
                for part in (content.get("parts") or [])
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            if texts:
                return "".join(texts)
    except AttributeError:
        return None
    return None


def plan_edit(
    system_instruction: str,
    user_content: str,
    client: httpx.Client | None = None,
) -> str:
    """Ask the Gemini text model for an edit plan; returns its raw text.

    The caller MUST run the text through app.planning.parse_plan_text —
    model output is never trusted directly. Raises GeminiNotConfigured
    when no key is set, GeminiError on provider failure.
    """
    if not config.GEMINI_API_KEY:
        raise GeminiNotConfigured(
            "AI Auto Edit is not configured on this engine: GEMINI_API_KEY is not set."
        )
    http = _client(client)
    try:
        resp = http.post(
            GEMINI_TEXT_URL,
            json=build_plan_payload(system_instruction, user_content),
            headers={
                "x-goog-api-key": config.GEMINI_API_KEY,
                "Content-Type": "application/json",
            },
        )
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not reach the Gemini API: {exc}") from exc
    if resp.status_code != 200:
        detail = ""
        try:
            detail = (resp.json().get("error") or {}).get("message", "")
        except ValueError:
            detail = ""
        raise GeminiError(
            f"Gemini API error (HTTP {resp.status_code}){': ' + detail if detail else ''}."
        )
    try:
        body = resp.json()
    except ValueError as exc:
        raise GeminiError("Gemini API returned an unreadable response.") from exc
    text = extract_text(body)
    if not text:
        raise GeminiError("Gemini returned an empty plan. Please try again.")
    return text


# ---------------------------------------------------------------------------
# Video — Veo via predictLongRunning (verified against Google's Veo docs,
# ai.google.dev/gemini-api/docs/veo):
#
# - POST {base}/models/{model}:predictLongRunning with the API key in the
#   `x-goog-api-key` header; body {"instances": [{"prompt": ...,
#   "image": {"bytesBase64Encoded": ..., "mimeType": ...} (optional)}],
#   "parameters": {"aspectRatio": "16:9"|"9:16", "durationSeconds": N}}.
# - The response names a long-running operation; poll GET {base}/{name}
#   until "done": true. The video lands at
#   response.generateVideoResponse.generatedSamples[0].video.uri and is
#   downloaded with the same API-key header (files are kept ~2 days).
# - Veo 3.1 accepts durationSeconds of 4, 6 or 8 only, and aspect ratios
#   16:9 / 9:16 — requests are snapped to what the model supports.
# ---------------------------------------------------------------------------
VEO_DURATIONS = (4, 6, 8)


def veo_duration(seconds: int) -> int:
    """Snap a requested clip length to a Veo-supported duration (4/6/8)."""
    return min(VEO_DURATIONS, key=lambda d: (abs(d - seconds), -d))


def veo_aspect_ratio(aspect_ratio: str | None) -> str:
    """Veo supports 16:9 and 9:16; everything else maps to 16:9."""
    return "9:16" if aspect_ratio == "9:16" else "16:9"


def _video_url() -> str:
    return (
        f"{config.GEMINI_API_BASE_URL}/models/"
        f"{config.GEMINI_VIDEO_MODEL}:predictLongRunning"
    )


def _api_headers() -> dict:
    return {
        "x-goog-api-key": config.GEMINI_API_KEY,
        "Content-Type": "application/json",
    }


def _provider_error(resp: httpx.Response, action: str) -> GeminiError:
    detail = ""
    try:
        detail = (resp.json().get("error") or {}).get("message", "")
    except ValueError:
        detail = ""
    return GeminiError(
        f"Gemini {action} failed (HTTP {resp.status_code})"
        f"{': ' + detail if detail else ''}."
    )


def build_video_payload(
    prompt: str,
    seconds: int,
    aspect_ratio: str | None,
    image_bytes: bytes | None = None,
    image_mime: str | None = None,
) -> dict:
    """The exact predictLongRunning request body for a Veo generation."""
    instance: dict = {"prompt": prompt}
    if image_bytes is not None:
        instance["image"] = {
            "bytesBase64Encoded": base64.b64encode(image_bytes).decode("ascii"),
            "mimeType": image_mime or "image/jpeg",
        }
    return {
        "instances": [instance],
        "parameters": {
            "aspectRatio": veo_aspect_ratio(aspect_ratio),
            "durationSeconds": veo_duration(seconds),
        },
    }


def create_video_operation(
    prompt: str,
    seconds: int,
    aspect_ratio: str | None,
    image_bytes: bytes | None = None,
    image_mime: str | None = None,
    client: httpx.Client | None = None,
) -> str:
    """Start a Veo generation; returns the long-running operation name."""
    if not config.GEMINI_API_KEY:
        raise GeminiNotConfigured(
            "Gemini video is not configured on this engine: GEMINI_API_KEY is not set."
        )
    http = _client(client)
    try:
        resp = http.post(
            _video_url(),
            json=build_video_payload(prompt, seconds, aspect_ratio, image_bytes, image_mime),
            headers=_api_headers(),
        )
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not reach the Gemini API: {exc}") from exc
    if resp.status_code != 200:
        raise _provider_error(resp, "video creation")
    try:
        body = resp.json()
    except ValueError as exc:
        raise GeminiError("Gemini API returned an unreadable response.") from exc
    name = body.get("name")
    if not name:
        raise GeminiError("Gemini API returned no operation name for the video job.")
    return str(name)


def poll_video_operation(
    operation_name: str,
    client: httpx.Client | None = None,
) -> dict:
    """One poll of a Veo operation.

    Returns {"status": "processing" | "completed" | "failed",
    "url": <download URI when completed>, "error": <text when failed>} —
    the same shape as the Agnes poller so the job runner can treat both
    providers alike.
    """
    if not config.GEMINI_API_KEY:
        raise GeminiNotConfigured(
            "Gemini video is not configured on this engine: GEMINI_API_KEY is not set."
        )
    http = _client(client)
    try:
        resp = http.get(
            f"{config.GEMINI_API_BASE_URL}/{operation_name}",
            headers=_api_headers(),
        )
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not reach the Gemini API: {exc}") from exc
    if resp.status_code != 200:
        raise _provider_error(resp, "video status check")
    try:
        body = resp.json()
    except ValueError as exc:
        raise GeminiError("Gemini API returned an unreadable status.") from exc
    if not body.get("done"):
        return {"status": "processing", "url": None, "error": None}
    error = body.get("error")
    if isinstance(error, dict) and error.get("message"):
        return {"status": "failed", "url": None, "error": str(error["message"])}
    samples = (
        (body.get("response") or {}).get("generateVideoResponse") or {}
    ).get("generatedSamples") or []
    uri = None
    if samples and isinstance(samples[0], dict):
        uri = (samples[0].get("video") or {}).get("uri")
    if not uri:
        return {
            "status": "failed",
            "url": None,
            "error": "Gemini finished the video job without a video URI.",
        }
    return {"status": "completed", "url": uri, "error": None}


def fetch_video_bytes(uri: str, client: httpx.Client | None = None) -> bytes:
    """Download a finished Veo video (the URI needs the API-key header)."""
    if not config.GEMINI_API_KEY:
        raise GeminiNotConfigured(
            "Gemini video is not configured on this engine: GEMINI_API_KEY is not set."
        )
    http = _client(client)
    try:
        resp = http.get(
            uri,
            headers={"x-goog-api-key": config.GEMINI_API_KEY},
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        raise GeminiError(f"Could not download the Gemini video: {exc}") from exc
    if resp.status_code != 200:
        raise _provider_error(resp, "video download")
    if not resp.content:
        raise GeminiError("Gemini returned an empty video file.")
    return resp.content
