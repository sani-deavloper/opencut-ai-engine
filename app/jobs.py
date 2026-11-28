"""Video job store + background poller.

Jobs wrap an EXTERNAL async provider (Agnes): the POST routes return as
soon as a job record exists; a background thread creates the Agnes task
and polls it. The store is an in-memory dict with write-through to a
JSON file on disk, reloaded at startup — so if the Render free instance
spins down or restarts mid-job, polling resumes against the same Agnes
video_id (Agnes keeps the task even while we sleep).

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
from .providers import agnes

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
        "result_url": None,
        "result_name": None,
        "error": None,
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


def _run_job(job_id: str) -> None:
    job = get_job(job_id)
    if job is None:
        return
    try:
        video_id = job.get("agnes_video_id")
        if not video_id:
            # Pace creations: Agnes free video is ~1 effective RPM.
            wait = _pacing_wait()
            if wait > 0:
                time.sleep(wait)
            mode = "keyframe" if job["kind"] == "image-to-video" else "text"
            video_id = agnes.create_video(
                prompt=job["prompt"],
                seconds=int(job["seconds"]),
                aspect_ratio=job["aspect_ratio"],
                mode=mode,
                first_frame=job.get("first_frame_url"),
            )
            _mark_video_create()
            _record_video_seconds(int(job["seconds"]))
            update_job(job_id, agnes_video_id=video_id, status="processing")
        else:
            update_job(job_id, status="processing")

        deadline = time.time() + config.JOB_TIMEOUT_SECONDS
        while time.time() < deadline:
            if get_job(job_id) is None:
                return  # record was pruned/reset — stop polling
            time.sleep(config.POLL_INTERVAL_SECONDS)
            try:
                result = agnes.poll_video(video_id)
            except agnes.AgnesError:
                continue  # transient — keep polling until the job deadline
            status = result.get("status")
            if status == "completed":
                _finish(job_id, result.get("url"))
                return
            if status == "failed":
                update_job(
                    job_id,
                    status="error",
                    error=result.get("error") or "Video generation failed.",
                )
                return
        update_job(job_id, status="error", error="provider timeout")
    except agnes.AgnesError as exc:
        update_job(job_id, status="error", error=str(exc))
    except Exception as exc:  # never let a worker thread die silently
        update_job(job_id, status="error", error=f"Internal error: {exc}")


def _finish(job_id: str, result_url: str | None) -> None:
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
        update_job(job_id, status="done", result_url=result_url, result_name=None)
        return
    update_job(
        job_id,
        status="done",
        result_url=storage.public_url(name),
        result_name=name,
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
