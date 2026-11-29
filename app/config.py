"""AI Engine configuration — everything comes from environment variables.

A minimal .env loader is included so no extra dependency is needed:
if a file named .env exists in the engine root, its KEY=VALUE lines are
loaded (existing environment variables always win).
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    env_file = BASE_DIR / ".env"
    if not env_file.is_file():
        return
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# --- Secrets (NEVER hardcode real values; env only) -------------------------
AGNES_API_KEY = os.environ.get("AGNES_API_KEY", "")
ENGINE_API_KEY = os.environ.get("ENGINE_API_KEY", "")
# Optional: enables the Gemini-powered /ai-edit endpoint. When unset the
# endpoint answers 503 (the editor shows an honest setup-pending state).
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# Optional: enables the Pollinations video step of the video fallback
# chain (gen.pollinations.ai requires an API key — free from
# enter.pollinations.ai). When unset the step is skipped and video jobs
# rely on Agnes -> Gemini Veo only.
POLLINATIONS_API_KEY = os.environ.get("POLLINATIONS_API_KEY", "")

# --- Service ---------------------------------------------------------------
# The engine's own public URL (Render URL). Used to build /files/ links
# that Agnes must fetch (image-to-video first frames) and result URLs.
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
] or ["*"]

# --- Storage ---------------------------------------------------------------
STORAGE_DIR = Path(os.environ.get("AI_STORAGE_DIR", str(BASE_DIR / "storage")))
FILES_DIR = STORAGE_DIR / "files"
JOBS_PATH = STORAGE_DIR / "jobs.json"

# --- Provider endpoints ------------------------------------------------------
AGNES_BASE_URL = os.environ.get("AGNES_BASE_URL", "https://apihub.agnes-ai.com/v1")
AGNES_POLL_URL = os.environ.get("AGNES_POLL_URL", "https://apihub.agnes-ai.com/agnesapi")
AGNES_VIDEO_MODEL = "agnes-video-2.5-flash"
AGNES_IMAGE_MODEL = "agnes-image-2.5-flash"

# --- Limits / TTLs -----------------------------------------------------------
JOB_TTL_MINUTES = _int("JOB_TTL_MINUTES", 60)
DEFAULT_VIDEO_SECONDS = _int("DEFAULT_VIDEO_SECONDS", 5)
DAILY_IMAGE_CAP = _int("DAILY_IMAGE_CAP", 400)
DAILY_VIDEO_SECONDS_CAP = _int("DAILY_VIDEO_SECONDS_CAP", 450)
POLLINATIONS_FALLBACK = _bool("POLLINATIONS_FALLBACK", True)
MAX_UPLOAD_MB = _int("AI_MAX_UPLOAD_MB", 10)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_PROMPT_CHARS = _int("AI_MAX_PROMPT_CHARS", 2000)
RATE_LIMIT_PER_MINUTE = _int("AI_RATE_LIMIT_PER_MINUTE", 30)

# Agnes free video tier is ~1 effective RPM: serialise video creations.
VIDEO_MIN_INTERVAL_SECONDS = _float("AI_VIDEO_MIN_INTERVAL_SECONDS", 60.0)
# Agnes free video queue saturation: a create answered with HTTP 503
# (error video_queue_full) created NO task and consumed NO quota — the
# provider's own guidance is to keep retrying. The job waits in its
# 'queued' state, retrying creation on this interval, up to this total
# budget, before failing honestly.
VIDEO_QUEUE_RETRY_SECONDS = _float("AI_VIDEO_QUEUE_RETRY_SECONDS", 20.0)
VIDEO_QUEUE_BUDGET_SECONDS = _int("AI_VIDEO_QUEUE_BUDGET_SECONDS", 900)
# The Agnes stage of the video fallback chain gets at most this much of
# the total queue budget before the job moves on to the next provider —
# a permanently full Agnes queue must not starve the fallback chain.
VIDEO_AGNES_QUEUE_BUDGET_SECONDS = _int("AI_VIDEO_AGNES_QUEUE_BUDGET_SECONDS", 240)
# Gemini Veo video model (fallback provider #1 for video jobs).
GEMINI_VIDEO_MODEL = os.environ.get("GEMINI_VIDEO_MODEL", "veo-3.1-fast-generate-preview")
GEMINI_API_BASE_URL = os.environ.get(
    "GEMINI_API_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"
).rstrip("/")
# --- Text to speech (Edge TTS, open-source edge-tts package, no key) --------
# One /tts request may carry a whole script (the editor allows up to
# 5000 words ≈ 30k characters); the provider chunks it server-side.
TTS_MAX_CHARS = _int("AI_TTS_MAX_CHARS", 30000)
TTS_CHUNK_CHARS = _int("AI_TTS_CHUNK_CHARS", 1800)
# Optional outbound proxy for the Edge TTS websocket (unset on Render;
# only needed behind restrictive egress).
TTS_PROXY = os.environ.get("EDGE_TTS_PROXY", "")

# Pollinations video (fallback provider #2): model on gen.pollinations.ai
# and a generous timeout — the GET itself generates the video.
POLLINATIONS_VIDEO_MODEL = os.environ.get("POLLINATIONS_VIDEO_MODEL", "veo")
POLLINATIONS_VIDEO_TIMEOUT_SECONDS = _float("AI_POLLINATIONS_VIDEO_TIMEOUT_SECONDS", 600.0)
POLL_INTERVAL_SECONDS = _float("AI_POLL_INTERVAL_SECONDS", 5.0)
JOB_TIMEOUT_SECONDS = _int("AI_JOB_TIMEOUT_SECONDS", 600)
HTTP_TIMEOUT_SECONDS = _float("AI_HTTP_TIMEOUT_SECONDS", 120.0)
IMAGE_RETRY_DELAY_SECONDS = _float("AI_IMAGE_RETRY_DELAY_SECONDS", 2.0)


def ensure_storage() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)
