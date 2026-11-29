"""Temp file hosting: uploads and finished results under /files/.

Files get random unguessable names and are deleted after
JOB_TTL_MINUTES by the cleanup pass. Downloads are streamed to disk —
file bytes are never held in memory (Render free tier has ~512 MB RAM).
"""
import re
import secrets
import shutil
import time
from pathlib import Path

import httpx

from . import config

_NAME_RE = re.compile(r"^[a-f0-9]{32}\.(jpg|jpeg|png|webp|mp4|mp3|wav)$")

CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}


def new_name(ext: str) -> str:
    ext = ext.lower()
    if not ext.startswith("."):
        ext = "." + ext
    return secrets.token_hex(16) + ext


def is_valid_name(name: str) -> bool:
    return bool(_NAME_RE.match(name or ""))


def file_path(name: str) -> Path:
    return config.FILES_DIR / name


def public_url(name: str, request_base: str = "") -> str:
    base = config.PUBLIC_BASE_URL or request_base.rstrip("/")
    return f"{base}/files/{name}"


def save_bytes(data: bytes, ext: str) -> str:
    config.ensure_storage()
    name = new_name(ext)
    file_path(name).write_bytes(data)
    return name


def save_stream(source, ext: str, max_bytes: int) -> tuple[str, int]:
    """Copy a readable stream to a new file, enforcing a size cap."""
    config.ensure_storage()
    name = new_name(ext)
    total = 0
    with open(file_path(name), "wb") as out:
        while True:
            chunk = source.read(1024 * 256)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                out.close()
                file_path(name).unlink(missing_ok=True)
                raise ValueError("file too large")
            out.write(chunk)
    return name, total


def download_to_file(url: str, dest: Path) -> None:
    """Stream a remote file to disk (used for Agnes results)."""
    config.ensure_storage()
    with httpx.Client(timeout=config.HTTP_TIMEOUT_SECONDS, follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as out:
                for chunk in resp.iter_bytes(1024 * 256):
                    out.write(chunk)


def ext_from_content_type(content_type: str, default: str = ".jpg") -> str:
    ct = (content_type or "").split(";")[0].strip().lower()
    for ext, known in CONTENT_TYPES.items():
        if known == ct:
            return ext
    return default


def cleanup_expired(ttl_minutes: int | None = None) -> int:
    """Delete hosted files older than the TTL. Returns the count removed."""
    ttl = (ttl_minutes if ttl_minutes is not None else config.JOB_TTL_MINUTES) * 60
    if not config.FILES_DIR.is_dir():
        return 0
    cutoff = time.time() - ttl
    removed = 0
    for path in config.FILES_DIR.iterdir():
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def remove(name: str) -> None:
    if is_valid_name(name):
        file_path(name).unlink(missing_ok=True)


def copy_in(path: Path, ext: str) -> str:
    config.ensure_storage()
    name = new_name(ext)
    shutil.copyfile(path, file_path(name))
    return name
