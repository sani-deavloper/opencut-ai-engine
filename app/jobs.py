"""Video job store + background worker.

Jobs wrap EXTERNAL video providers behind a fallback chain —
Agnes -> Gemini Veo -> Pollinations: the POST routes return as soon as
a job record exists; a background thread walks the chain until one
provider produces the video (or all fail, and the job error carries
the real provider error text). The store is an in-memory dict with
write-through to a JSON file on disk, reloaded at startup — so if the
Render free instance spins down or restarts mid-job, polling resumes
against the same provider task id (providers keep the task even while
we sleep).

Guardrails (spec §6.5): max 1 active video job engine-wide, video
creations paced >= VIDEO_MIN_INTERVAL_SECONDS apart (Agnes free video
is ~1 effective RPM), and daily soft caps on images / video-seconds.
"""
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import config, storage
from .providers import agnes, gemini, pollinations

_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_meta: dict = {
    "last_video_create_at": 0.0,
    "counter_date": "",
    "images_today": 0,
    "video_seconds_today": 0,
}


# ---------------------------------------------------------------------------
# Persistence (write-through JSON)
# ---------------------------------------------------------------------------
def _persist() -> None:
    config.ensure_storage()
    tmp = config.JOBS_PATH.with_suffix(".tmp")
    data = {"jobs": _jobs, "meta": _meta}
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(config.JOBS_PATH)


def load() -> None:
    """Reload the store from disk (called at startup)."""
    global _jobs, _meta
    if not config.JOBS_PATH.is_file():
        return
    try:
        data = json.loads(config.JOBS_PATH.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return
    with _lock:
        _jobs = data.get("jobs") or {}
        saved_meta = data.get("meta") or {}
        _meta.update(saved_meta)
        _roll_counter_day_locked()


def reset_store() -> None:
    """Clear all jobs and counters (used by the test suite)."""
    with _lock:
        _jobs.clear()
        _meta.update(
            {
                "last_video_create_at": 0.0,
                "counter_date": "",
                "images_today": 0,
                "video_seconds_today": 0,
            }
        )
        _roll_counter_day_locked()
        _persist()


# ---------------------------------------------------------------------------
# Daily counters
# ---------------------------------------------------------------------------
def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _roll_counter_day_locked() -> None:
    today = _today()
    if _meta.get("counter_date") != today:
        _meta["counter_date"] = today
        _meta["images_today"] = 0
        _meta["video_seconds_today"] = 0


def check_image_cap() -> str | None:
    with _lock:
        _roll_counter_day_locked()
        if _meta["images_today"] >= config.DAILY_IMAGE_CAP:
            return (
                f"Daily image limit reached ({config.DAILY_IMAGE_CAP}/day). "
                "Please try again tomorrow."
            )
    return None


def record_image() -> None:
    with _lock:
        _roll_counter_day_locked()
        _meta["images_today"] += 1
        _persist()


def check_video_cap(seconds: int) -> str | None:
    with _lock:
        _roll_counter_day_locked()
        if _meta["video_seconds_today"] + seconds > config.DAILY_VIDEO_SECONDS_CAP:
            return (
                f"Daily video limit reached ({config.DAILY_VIDEO_SECONDS_CAP} "
                "video-seconds/day). Please try again tomorrow."
            )
    return None


def _record_video_seconds(seconds: int) -> None:
    with _lock:
        _roll_counter_day_locked()
        _meta["video_seconds_today"] += seconds
        _persist()


# ---------------------------------------------------------------------------
# Job CRUD + guards
# ---------------------------------------------------------------------------
def create_job(kind: str, prompt: str, seconds: int, aspect_ratio: str,
               first_frame_name: str | None = None,
               first_frame_url: str | None = None) -> dict:
    job = {
        "id": uuid.uuid4().hex,
        "kind": kind,  # "text-to-video" | "image-to-video"
        "status": "queued",
        "prompt": prompt,
        "seconds": seconds,
        "aspect_ratio": aspect_ratio,
        "first_frame_name": first_frame_name,
        "first_frame_url": first_frame_url,
        "agnes_video_id": None,
        # Video fallback chain state: which provider is working on the
        # job ("agnes" | "gemini-veo" | "pollinations") and, for Veo,
        # the long-running operation name (Agnes keeps agnes_video_id).
        # The chain always starts at Agnes, so the record is born with it.
        "provider": "agnes",
        "provider_job_id": None,
        "seconds_recorded": False,
        "result_url": None,
        "result_name": None,
        "error": None,
        # Human-readable state detail for non-error waiting states
        # (currently: waiting out a full Agnes free queue).
        "message": None,
        "queue_attempts": 0,
        "queue_since": None,
        # Set when a keyframe create was rejected (HTTP 400) and the
        # job retried in reference mode (see _create_with_queue_retry).
        "mode_fallback": False,
        "created_at": time.time(),
    }
    with _lock:
        _jobs[job["id"]] = job
        _persist()
    return job


def get_job(job_id: str) -> dict | None:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


def update_job(job_id: str, **fields) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job.update(fields)
        _persist()


def active_video_job() -> dict | None:
    """The one video job currently queued/processing, if any."""
    with _lock:
        for job in _jobs.values():
            if job["status"] in ("queued", "processing"):
                return dict(job)
    return None


def _pacing_wait() -> float:
    with _lock:
        elapsed = time.time() - float(_meta.get("last_video_create_at") or 0.0)
    return max(0.0, config.VIDEO_MIN_INTERVAL_SECONDS - elapsed)


def _mark_video_create() -> None:
    with _lock:
        _meta["last_video_create_at"] = time.time()
        _persist()


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------
def start_job(job_id: str) -> None:
    thread = threading.Thread(target=_run_job, args=(job_id,), daemon=True)
    thread.start()


def resume_unfinished() -> None:
    """At startup: resume polling/creating for jobs left mid-flight."""
    with _lock:
        pending = [
            job_id
            for job_id, job in _jobs.items()
            if job["status"] in ("queued", "processing")
        ]
    for job_id in pending:
        start_job(job_id)


QUEUE_FULL_MESSAGE = "Agnes free queue is full — waiting for a slot"
QUEUE_EXPIRED_MESSAGE = (
    "The Agnes free video queue stayed full and no slot opened up in "
    "time. Please try again later."
)


def _create_with_queue_retry(job_id: str, job: dict, deadline: float) -> str | None:
    """Create the Agnes task, waiting out a saturated free queue.

    Agnes answers queue saturation with HTTP 503 (video_queue_full):
    no task is created and no quota is consumed, so the job stays in
    its 'queued' state — with QUEUE_FULL_MESSAGE exposed via /status —
    and creation is retried every VIDEO_QUEUE_RETRY_SECONDS until
    `deadline` (this provider stage's share of the job's overall queue
    budget). Any other provider error propagates immediately. Returns
    None if the job record vanished (store reset/pruned) while waiting.
    """
    mode = "keyframe" if job["kind"] == "image-to-video" else "text"
    attempts = 0
    reference_fallback_used = False
    while True:
        try:
            return agnes.create_video(
                prompt=job["prompt"],
                seconds=int(job["seconds"]),
                aspect_ratio=job["aspect_ratio"],
                mode=mode,
                first_frame=job.get("first_frame_url"),
            )
        except agnes.AgnesValidationError:
            # Keyframe mode rejected the request (HTTP 400). Agnes
            # documents a second image-input shape — reference mode
            # (images: [url]) — for the same job flow, so retry ONCE
            # with it before failing the job. The provider's own error
            # text rides on the exception, so if the fallback also
            # fails, the job error says exactly what Agnes rejected.
            if (
                job["kind"] == "image-to-video"
                and mode == "keyframe"
                and not reference_fallback_used
            ):
                reference_fallback_used = True
                mode = "reference"
                if get_job(job_id) is None:
                    return None
                update_job(
                    job_id,
                    status="queued",
                    message=(
                        "Keyframe mode was rejected — retrying with "
                        "reference mode"
                    ),
                    mode_fallback=True,
                )
                continue
            raise
        except agnes.AgnesQueueFull:
            attempts += 1
            if time.time() >= deadline:
                raise agnes.AgnesError(QUEUE_EXPIRED_MESSAGE) from None
            current = get_job(job_id)
            if current is None:
                return None
            update_job(
                job_id,
                status="queued",
                message=QUEUE_FULL_MESSAGE,
                queue_attempts=attempts,
                queue_since=current.get("queue_since") or time.time(),
            )
            # Wait for the next retry slot, bailing out if the job
            # record disappears (store reset/pruned) meanwhile.
            wait_end = time.time() + min(
                config.VIDEO_QUEUE_RETRY_SECONDS,
                max(0.0, deadline - time.time()),
            )
            while time.time() < wait_end:
                if get_job(job_id) is None:
                    return None
                time.sleep(min(0.5, wait_end - time.time()))


def _record_seconds_once(job_id: str, job: dict) -> None:
    """Count the job's seconds against the daily cap exactly once —
    when the first provider accepts the job, whichever provider that is."""
    current = get_job(job_id)
    if current is None or current.get("seconds_recorded"):
        return
    _record_video_seconds(int(job["seconds"]))
    update_job(job_id, seconds_recorded=True)


def _poll_agnes(job_id: str, video_id: str) -> str | None:
    """Poll an Agnes task to completion.

    Returns None when the job is finished (done) or its record vanished;
    otherwise the provider's failure text, so the chain can move on to
    the next provider.
    """
    deadline = time.time() + config.JOB_TIMEOUT_SECONDS
    while time.time() < deadline:
        if get_job(job_id) is None:
            return None  # record was pruned/reset — stop polling
        time.sleep(config.POLL_INTERVAL_SECONDS)
        try:
            result = agnes.poll_video(video_id)
        except agnes.AgnesError:
            continue  # transient — keep polling until the job deadline
        status = result.get("status")
        if status == "completed":
            _finish(job_id, result.get("url"), provider="agnes")
            return None
        if status == "failed":
            return result.get("error") or "Video generation failed."
    return "provider timeout"


def _poll_veo(job_id: str, operation_name: str) -> str | None:
    """Poll a Veo operation to completion (same contract as _poll_agnes)."""
    deadline = time.time() + config.JOB_TIMEOUT_SECONDS
    while time.time() < deadline:
        if get_job(job_id) is None:
            return None
        time.sleep(config.POLL_INTERVAL_SECONDS)
        try:
            result = gemini.poll_video_operation(operation_name)
        except gemini.GeminiError:
            continue  # transient — keep polling until the job deadline
        status = result.get("status")
        if status == "completed":
            try:
                data = gemini.fetch_video_bytes(result["url"])
            except gemini.GeminiError as exc:
                return str(exc)
            _finish_bytes(job_id, data, provider="gemini-veo")
            return None
        if status == "failed":
            return result.get("error") or "Video generation failed."
    return "Gemini Veo timed out while generating the video."


def _run_veo_stage(job_id: str, job: dict) -> str | None:
    """Gemini Veo stage. None = job finished/gone; else failure text."""
    update_job(
        job_id,
        provider="gemini-veo",
        status="processing",
        message="Generating your video with Gemini Veo…",
    )
    image_bytes = None
    image_mime = None
    if job["kind"] == "image-to-video" and job.get("first_frame_name"):
        # Veo takes the first frame inline (base64) — read the hosted
        # upload back from engine storage. If it is gone (TTL cleanup),
        # fall back to a text-only Veo generation rather than failing.
        frame_path = storage.file_path(job["first_frame_name"])
        try:
            image_bytes = frame_path.read_bytes()
            image_mime = storage.CONTENT_TYPES.get(
                frame_path.suffix.lower(), "image/jpeg"
            )
        except OSError:
            image_bytes = None
    try:
        operation = gemini.create_video_operation(
            prompt=job["prompt"],
            seconds=int(job["seconds"]),
            aspect_ratio=job["aspect_ratio"],
            image_bytes=image_bytes,
            image_mime=image_mime,
        )
    except gemini.GeminiError as exc:
        return str(exc)
    _record_seconds_once(job_id, job)
    update_job(job_id, provider_job_id=operation)
    return _poll_veo(job_id, operation)


def _run_pollinations_stage(job_id: str, job: dict) -> str | None:
    """Pollinations video stage. None = job finished; else failure text."""
    update_job(
        job_id,
        provider="pollinations",
        status="processing",
        message="Generating your video with Pollinations…",
    )
    try:
        data = pollinations.generate_video(
            prompt=job["prompt"],
            seconds=int(job["seconds"]),
            aspect_ratio=job["aspect_ratio"],
            image_url=(
                job.get("first_frame_url")
                if job["kind"] == "image-to-video"
                else None
            ),
        )
    except pollinations.PollinationsError as exc:
        return str(exc)
    _record_seconds_once(job_id, job)
    _finish_bytes(job_id, data, provider="pollinations")
    return None


def _run_chain(job_id: str, job: dict) -> None:
    """Walk Agnes -> Gemini Veo -> Pollinations until one succeeds.

    The job's overall queue/create budget is VIDEO_QUEUE_BUDGET_SECONDS
    (~15 min); the Agnes stage's queue-wait is capped at
    VIDEO_AGNES_QUEUE_BUDGET_SECONDS of it so a permanently full Agnes
    queue cannot starve the fallback providers. Providers that are not
    configured are skipped. If every attempted provider fails, the job
    error carries the real provider error text (verbatim when only one
    provider was attempted).
    """
    errors: list[tuple[str, str]] = []
    chain_start = time.time()
    chain_deadline = chain_start + config.VIDEO_QUEUE_BUDGET_SECONDS

    # --- Stage 1: Agnes ------------------------------------------------
    agnes_deadline = min(
        chain_deadline,
        chain_start + config.VIDEO_AGNES_QUEUE_BUDGET_SECONDS,
    )
    try:
        # Pace creations: Agnes free video is ~1 effective RPM.
        wait = _pacing_wait()
        if wait > 0:
            time.sleep(wait)
        video_id = _create_with_queue_retry(job_id, job, agnes_deadline)
        if video_id is None:
            return  # record was pruned/reset while waiting
        _mark_video_create()
        _record_seconds_once(job_id, job)
        update_job(
            job_id, agnes_video_id=video_id, status="processing", message=None
        )
        failure = _poll_agnes(job_id, video_id)
        if failure is None:
            return  # done (or record gone)
        errors.append(("Agnes", failure))
    except agnes.AgnesError as exc:
        errors.append(("Agnes", str(exc)))

    if get_job(job_id) is None:
        return

    # --- Stage 2: Gemini Veo (only when a Gemini key is configured) ----
    if gemini.is_configured():
        failure = _run_veo_stage(job_id, job)
        if failure is None:
            return
        errors.append(("Gemini Veo", failure))
        if get_job(job_id) is None:
            return

    # --- Stage 3: Pollinations video (only when its key is configured) -
    if pollinations.video_configured():
        failure = _run_pollinations_stage(job_id, job)
        if failure is None:
            return
        errors.append(("Pollinations", failure))

    if len(errors) == 1:
        error_text = errors[0][1]
    else:
        error_text = " · ".join(f"{name}: {text}" for name, text in errors)
    update_job(job_id, status="error", error=error_text, message=None)


def _run_job(job_id: str) -> None:
    job = get_job(job_id)
    if job is None:
        return
    try:
        if job.get("agnes_video_id"):
            # Resume: an Agnes task already exists — keep polling it.
            update_job(job_id, status="processing", message=None)
            failure = _poll_agnes(job_id, job["agnes_video_id"])
            if failure is not None:
                update_job(job_id, status="error", error=failure, message=None)
            return
        if job.get("provider") == "gemini-veo" and job.get("provider_job_id"):
            # Resume: a Veo operation already exists — keep polling it.
            update_job(job_id, status="processing", message=None)
            failure = _poll_veo(job_id, job["provider_job_id"])
            if failure is not None:
                update_job(job_id, status="error", error=failure, message=None)
            return
        _run_chain(job_id, job)
    except agnes.AgnesError as exc:
        update_job(job_id, status="error", error=str(exc))
    except Exception as exc:  # never let a worker thread die silently
        update_job(job_id, status="error", error=f"Internal error: {exc}")


def _finish(job_id: str, result_url: str | None, provider: str = "agnes") -> None:
    """Download the finished MP4 into /files/ storage and mark done.

    The engine serves the result from its own /files/ URL because Agnes
    result-URL expiry is undocumented. If the download itself fails,
    fall back to passing the provider URL through rather than losing
    the generation.
    """
    if not result_url:
        update_job(job_id, status="error", error="Provider finished without a video URL.")
        return
    name = storage.new_name(".mp4")
    dest: Path = storage.file_path(name)
    try:
        storage.download_to_file(result_url, dest)
    except Exception:
        update_job(
            job_id,
            status="done",
            result_url=result_url,
            result_name=None,
            provider=provider,
            message=None,
        )
        return
    update_job(
        job_id,
        status="done",
        result_url=storage.public_url(name),
        result_name=name,
        provider=provider,
        message=None,
    )


def _finish_bytes(job_id: str, data: bytes, provider: str) -> None:
    """Mark done for providers that hand back the MP4 bytes directly
    (Veo download, Pollinations) — host them under /files/ like Agnes."""
    name = storage.save_bytes(data, ".mp4")
    update_job(
        job_id,
        status="done",
        result_url=storage.public_url(name),
        result_name=name,
        provider=provider,
        message=None,
    )


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------
def cleanup_expired() -> dict:
    """Delete expired hosted files and prune old finished job records."""
    removed_files = storage.cleanup_expired()
    cutoff = time.time() - config.JOB_TTL_MINUTES * 60
    removed_jobs = 0
    with _lock:
        stale = [
            job_id
            for job_id, job in _jobs.items()
            if job["status"] in ("done", "error") and job.get("created_at", 0) < cutoff
        ]
        for job_id in stale:
            del _jobs[job_id]
            removed_jobs += 1
        if stale:
            _persist()
    return {"files": removed_files, "jobs": removed_jobs}
