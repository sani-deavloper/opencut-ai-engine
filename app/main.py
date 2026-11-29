"""OpenCut Studio AI Engine — FastAPI application.

Serves three AI tools to the OpenCut Studio editor (contract:
AI-ENGINE-SPEC.md §6.1):

  GET  /health             liveness (no auth; keep-alive cron target)
  POST /text-to-image      JSON {prompt, width, height} — synchronous
  POST /text-to-video      JSON {prompt, seconds?, aspect_ratio?} -> job_id
  POST /image-to-video     multipart image + prompt -> job_id
  POST /ai-edit            multipart image + instruction — synchronous
                           (Google Gemini; 503 when GEMINI_API_KEY unset)
  POST /ai-plan            JSON {prompt, project} -> validated edit plan
                           (Google Gemini text; 503 when key unset)
  GET  /tts/voices         curated Edge TTS voice list (Hindi first)
  POST /tts                JSON {text, voice?, rate?} -> one MP3
                           (open-source edge-tts; long texts are chunked
                           server-side and joined with ffmpeg)
  GET  /status/{job_id}    job state; result_url when done
  GET  /files/{name}       temporarily hosted upload / result (no auth —
                           Agnes must fetch uploads; names are unguessable
                           and files are TTL-deleted)

Auth: X-API-Key (or Authorization: Bearer) on everything except
/health and /files/*. All provider calls live in app/providers/ so the
provider can be swapped without touching this contract.
"""
import base64
import json
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from . import config, jobs, planning, storage
from .providers import agnes, gemini, pollinations, tts
from .security import rate_limit, require_api_key

app = FastAPI(title="OpenCut Studio AI Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Consistent JSON errors: {"success": false, "error": "..."}
# ---------------------------------------------------------------------------
@app.exception_handler(HTTPException)
async def http_error_handler(_request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": str(exc.detail)},
    )


@app.on_event("startup")
def _startup() -> None:
    if not config.ENGINE_API_KEY:
        raise RuntimeError(
            "ENGINE_API_KEY is not set. Refusing to start an unauthenticated "
            "AI engine. Set it in the environment or in ai-engine/.env."
        )
    if not config.AGNES_API_KEY:
        raise RuntimeError(
            "AGNES_API_KEY is not set. The engine cannot call its provider "
            "without it. Set it in the environment or in ai-engine/.env."
        )
    config.ensure_storage()
    jobs.load()
    jobs.cleanup_expired()
    jobs.resume_unfinished()
    _start_cleanup_loop()


def _start_cleanup_loop() -> None:
    def loop() -> None:
        while True:
            time.sleep(600)
            try:
                jobs.cleanup_expired()
            except Exception:
                pass

    threading.Thread(target=loop, daemon=True).start()


# ---------------------------------------------------------------------------
# Request models / validation helpers
# ---------------------------------------------------------------------------
class TextToImageIn(BaseModel):
    prompt: str
    width: int | None = None
    height: int | None = None


class TextToVideoIn(BaseModel):
    prompt: str
    seconds: int | None = None
    aspect_ratio: str | None = None


class AiPlanIn(BaseModel):
    prompt: str
    project: dict | None = None


class TtsIn(BaseModel):
    text: str
    voice: str | None = None
    rate: str | None = None


ALLOWED_ASPECT_RATIOS = set(agnes.SUPPORTED_RATIOS) | {"21:9"}


def _clean_prompt(prompt: str) -> str:
    prompt = (prompt or "").strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="A prompt is required.")
    if len(prompt) > config.MAX_PROMPT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt is too long (max {config.MAX_PROMPT_CHARS} characters).",
        )
    return prompt


def _clean_seconds(seconds: int | None) -> int:
    if seconds is None:
        return config.DEFAULT_VIDEO_SECONDS
    if seconds < 4 or seconds > 12:
        raise HTTPException(
            status_code=400,
            detail='Video length must be between 4 and 12 seconds.',
        )
    return seconds


def _clean_aspect_ratio(aspect_ratio: str | None) -> str:
    if not aspect_ratio:
        return "16:9"
    if aspect_ratio not in ALLOWED_ASPECT_RATIOS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported aspect_ratio '{aspect_ratio}'.",
        )
    return aspect_ratio


def _guard_new_video_job(seconds: int) -> None:
    """Concurrency + daily-cap guardrails for video jobs (spec §6.5)."""
    active = jobs.active_video_job()
    if active is not None:
        raise HTTPException(
            status_code=429,
            detail=(
                "A video is already being generated. The free AI tier allows "
                "one video at a time — please wait for it to finish."
            ),
        )
    cap_error = jobs.check_video_cap(seconds)
    if cap_error:
        raise HTTPException(status_code=429, detail=cap_error)


def _request_base(request: Request) -> str:
    return str(request.base_url).rstrip("/")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {"success": True, "provider": "agnes"}


@app.post("/text-to-image", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def text_to_image(body: TextToImageIn, request: Request):
    prompt = _clean_prompt(body.prompt)
    cap_error = jobs.check_image_cap()
    if cap_error:
        raise HTTPException(status_code=429, detail=cap_error)

    provider = "agnes"
    try:
        result = agnes.generate_image(prompt, body.width, body.height)
    except agnes.AgnesError as exc:
        if not config.POLLINATIONS_FALLBACK:
            raise HTTPException(status_code=502, detail=str(exc))
        # Fallback: Pollinations Classic (keyless, returns JPEG bytes).
        try:
            image_bytes = pollinations.fetch_image(prompt, body.width, body.height)
        except pollinations.PollinationsError as fallback_exc:
            raise HTTPException(
                status_code=502,
                detail=f"{exc} Fallback also failed: {fallback_exc}",
            )
        name = storage.save_bytes(image_bytes, ".jpg")
        jobs.record_image()
        return {
            "success": True,
            "result_url": storage.public_url(name, _request_base(request)),
            "provider": "pollinations",
        }

    jobs.record_image()
    # Re-host the result on the engine's own /files/ URL: Agnes result-URL
    # expiry is undocumented, so the editor must not depend on it.
    if result.get("b64_json"):
        try:
            raw = base64.b64decode(result["b64_json"])
        except ValueError:
            raw = b""
        if raw:
            name = storage.save_bytes(raw, ".png")
            return {
                "success": True,
                "result_url": storage.public_url(name, _request_base(request)),
                "provider": provider,
            }
    if result.get("url"):
        name = storage.new_name(".png")
        try:
            storage.download_to_file(result["url"], storage.file_path(name))
            return {
                "success": True,
                "result_url": storage.public_url(name, _request_base(request)),
                "provider": provider,
            }
        except Exception:
            # Re-hosting failed — pass the provider URL through rather
            # than losing the generation.
            return {"success": True, "result_url": result["url"], "provider": provider}
    raise HTTPException(status_code=502, detail="Image provider returned no image.")


@app.post("/text-to-video", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def text_to_video(body: TextToVideoIn):
    prompt = _clean_prompt(body.prompt)
    seconds = _clean_seconds(body.seconds)
    aspect_ratio = _clean_aspect_ratio(body.aspect_ratio)
    _guard_new_video_job(seconds)
    job = jobs.create_job("text-to-video", prompt, seconds, aspect_ratio)
    jobs.start_job(job["id"])
    return {"success": True, "job_id": job["id"]}


@app.post("/image-to-video", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def image_to_video(
    request: Request,
    image: UploadFile = File(...),
    prompt: str = Form(...),
    seconds: int | None = Form(None),
    aspect_ratio: str | None = Form(None),
):
    prompt = _clean_prompt(prompt)
    seconds = _clean_seconds(seconds)
    aspect_ratio = _clean_aspect_ratio(aspect_ratio)

    ext = Path(image.filename or "").suffix.lower()
    content_type = (image.content_type or "").lower()
    ext_by_type = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        ext = ext_by_type.get(content_type, "")
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG or WebP images are accepted.",
        )
    if ext == ".jpeg":
        ext = ".jpg"

    _guard_new_video_job(seconds)

    # Host the upload at the engine's own public /files/ URL — Agnes
    # fetches the first frame from there (no base64 for video).
    try:
        name, _size = storage.save_stream(image.file, ext, config.MAX_UPLOAD_BYTES)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Image is too large (max {config.MAX_UPLOAD_MB} MB).",
        )
    first_frame_url = storage.public_url(name, _request_base(request))

    job = jobs.create_job(
        "image-to-video",
        prompt,
        seconds,
        aspect_ratio,
        first_frame_name=name,
        first_frame_url=first_frame_url,
    )
    jobs.start_job(job["id"])
    return {"success": True, "job_id": job["id"]}


def _clean_instruction(instruction: str) -> str:
    instruction = (instruction or "").strip()
    if not instruction:
        raise HTTPException(status_code=400, detail="An edit instruction is required.")
    if len(instruction) > config.MAX_PROMPT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Instruction is too long (max {config.MAX_PROMPT_CHARS} characters).",
        )
    return instruction


def _image_upload_ext(image: UploadFile) -> str:
    """Validate an uploaded image like /image-to-video does; return its ext."""
    ext = Path(image.filename or "").suffix.lower()
    content_type = (image.content_type or "").lower()
    ext_by_type = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp",
    }
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        ext = ext_by_type.get(content_type, "")
    if ext not in (".jpg", ".jpeg", ".png", ".webp"):
        raise HTTPException(
            status_code=400,
            detail="Only JPEG, PNG or WebP images are accepted.",
        )
    return ".jpg" if ext == ".jpeg" else ext


@app.post("/ai-edit", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def ai_edit(
    request: Request,
    image: UploadFile = File(...),
    instruction: str = Form(...),
):
    """Edit an uploaded image with Google Gemini (gemini-2.5-flash-image).

    Synchronous, same response shape as /text-to-image. When the engine
    has no GEMINI_API_KEY this answers 503 — the editor shows its honest
    "AI Edit needs a Google AI Studio key" state instead of a fake edit.
    """
    instruction = _clean_instruction(instruction)
    if not gemini.is_configured():
        raise HTTPException(
            status_code=503,
            detail=(
                "AI Edit is not configured on this engine: set the "
                "GEMINI_API_KEY environment variable (a Google AI Studio "
                "key) to enable it."
            ),
        )
    ext = _image_upload_ext(image)
    cap_error = jobs.check_image_cap()
    if cap_error:
        raise HTTPException(status_code=429, detail=cap_error)

    # The Gemini payload embeds the image as base64, so the bytes are
    # needed in memory — read with the same cap as the other uploads.
    data = image.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Image is too large (max {config.MAX_UPLOAD_MB} MB).",
        )
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")

    mime_by_ext = {".jpg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
    try:
        edited, out_mime = gemini.edit_image(data, mime_by_ext[ext], instruction)
    except gemini.GeminiNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except gemini.GeminiError as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    out_ext = {v: k for k, v in mime_by_ext.items()}.get(out_mime.lower(), ".png")
    name = storage.save_bytes(edited, out_ext)
    jobs.record_image()
    return {
        "success": True,
        "result_url": storage.public_url(name, _request_base(request)),
        "provider": "gemini",
    }


@app.post("/ai-plan", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def ai_plan(body: AiPlanIn):
    """Plan an edit from a plain-language instruction (AI Auto Edit).

    Gemini (text model) proposes a plan; app.planning validates it
    strictly against the editor's real capabilities before anything is
    returned — unknown actions are dropped, numbers clamped, and parts
    of the request the editor cannot do come back as plain notes.
    """
    prompt = _clean_prompt(body.prompt)
    if not gemini.is_configured():
        raise HTTPException(
            status_code=503,
            detail=(
                "AI Auto Edit is not configured on this engine: set the "
                "GEMINI_API_KEY environment variable (a Google AI Studio "
                "key) to enable it."
            ),
        )
    project = body.project if isinstance(body.project, dict) else {}
    user_content = (
        "Project summary (JSON):\n"
        + json.dumps(project, ensure_ascii=False)[:8000]
        + "\n\nUser's editing request:\n"
        + prompt
    )
    try:
        raw_text = gemini.plan_edit(planning.SYSTEM_INSTRUCTION, user_content)
    except gemini.GeminiNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except gemini.GeminiError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    try:
        plan = planning.parse_plan_text(raw_text, project)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    return {
        "success": True,
        "actions": plan["actions"],
        "notes": plan["notes"],
        "provider": "gemini",
    }


@app.get("/tts/voices", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def tts_voices():
    """The curated Edge TTS voice list (ids verified against Microsoft's
    live voice catalogue). Hindi voices come first — the editor's
    audience is Indian — then Indian/US/British English."""
    return {"success": True, "voices": tts.VOICES, "provider": "edge-tts"}


@app.post("/tts", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def text_to_speech(body: TtsIn, request: Request):
    """Synthesise speech with Edge TTS (open-source, no provider key).

    Synchronous: returns one MP3 on the engine's /files/ hosting. Long
    texts (the editor allows up to ~5000 words) are chunked server-side
    and joined into a single file by the provider module.
    """
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text is required.")
    if len(text) > config.TTS_MAX_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Text is too long (max {config.TTS_MAX_CHARS} characters).",
        )
    voice = body.voice or tts.DEFAULT_VOICE
    if not tts.is_valid_voice(voice):
        raise HTTPException(
            status_code=400,
            detail=f"Unknown voice '{voice}'. Use one of the /tts/voices ids.",
        )
    try:
        rate = tts.normalize_rate(body.rate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    name = storage.new_name(".mp3")
    dest = storage.file_path(name)
    try:
        chunks = tts.synthesize_to_file(text, voice, rate, dest)
    except tts.TtsError as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=502, detail=str(exc))
    return {
        "success": True,
        "result_url": storage.public_url(name, _request_base(request)),
        "provider": "edge-tts",
        "voice": voice,
        "characters": len(text),
        "chunks": chunks,
    }


@app.get("/status/{job_id}", dependencies=[Depends(require_api_key), Depends(rate_limit)])
def status(job_id: str, request: Request):
    job = jobs.get_job(job_id)
    if job is None:
        # Unknown job (expired, or the store was lost on a redeploy):
        # a clean error state, never a 500 (spec §6.6).
        return {
            "success": True,
            "status": "error",
            "result_url": None,
            "url": None,
            "error": "job expired — please generate again",
            "message": None,
            "provider": None,
        }
    result_url = job.get("result_url")
    if job["status"] == "done" and job.get("result_name"):
        # Rebuild from this request's base if PUBLIC_BASE_URL is unset.
        result_url = storage.public_url(job["result_name"], _request_base(request))
    return {
        "success": True,
        "status": job["status"],
        "result_url": result_url,
        "url": result_url,
        "error": job.get("error"),
        # Waiting-state detail (e.g. 'queued' while the Agnes free
        # queue is full) so clients can show an honest waiting message.
        "message": job.get("message"),
        # Which provider in the fallback chain is working on / produced
        # this video: "agnes" | "gemini-veo" | "pollinations".
        "provider": job.get("provider"),
    }


@app.get("/files/{name}")
def serve_file(name: str):
    if not storage.is_valid_name(name):
        raise HTTPException(status_code=404, detail="File not found.")
    path = storage.file_path(name)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    media_type = storage.CONTENT_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return FileResponse(path, media_type=media_type)
