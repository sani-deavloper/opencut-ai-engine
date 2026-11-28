"""Google Gemini provider — AI Edit (image editing) only.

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
