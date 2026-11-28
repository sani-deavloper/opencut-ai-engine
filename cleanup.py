#!/usr/bin/env python3
"""Standalone cleanup for the OpenCut Studio AI Engine.

Deletes expired hosted files (uploads + results) and prunes finished
job records older than JOB_TTL_MINUTES. The engine also cleans up at
startup and periodically in-process; this script exists for cron use,
mirroring the Chunnu Media Engine pattern.

Usage:  python cleanup.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import jobs  # noqa: E402


def main() -> int:
    removed = jobs.cleanup_expired()
    print(json.dumps({"removed": removed}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
