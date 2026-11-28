# OpenCut Studio AI Engine

FastAPI backend for the OpenCut Studio editor's three AI tools —
**Text to Image**, **Image to Video**, **Text to Video** — powered by
Agnes AI (`agnes-image-2.5-flash` / `agnes-video-2.5-flash`, currently
$0 under Agnes's limited-time trial pricing), with Pollinations Classic
as a keyless text-to-image fallback. Design and verified provider
contracts: `../AI-ENGINE-SPEC.md`.

Same deployment pattern as the Chunnu Media Engine: one small Docker
service on Render's free tier, secrets in env vars only, `/health` for
the keep-alive cron.

## Routes (frontend contract)

| Route | Auth | Input | Returns |
|---|---|---|---|
| `GET /health` | no | — | `{"success": true, "provider": "agnes"}` |
| `POST /text-to-image` | key | JSON `{prompt, width, height}` | `{"success": true, "result_url": "...", "provider": "agnes"\|"pollinations"}` |
| `POST /text-to-video` | key | JSON `{prompt, seconds?, aspect_ratio?}` | `{"success": true, "job_id": "..."}` |
| `POST /image-to-video` | key | multipart `image` file + `prompt` form field (+ optional `seconds`, `aspect_ratio`) | `{"success": true, "job_id": "..."}` |
| `GET /status/{job_id}` | key | — | `{"success": true, "status": "queued\|processing\|done\|error", "result_url": ..., "error": ...}` |
| `GET /files/{name}` | no | — | temporarily hosted upload/result bytes (unguessable names, TTL-deleted) |

Auth is `X-API-Key: <ENGINE_API_KEY>` (or `Authorization: Bearer ...`)
on every route except `/health` and `/files/*`.

Behaviour notes:

- **Text to image** is synchronous. Agnes results are downloaded and
  re-hosted from the engine's own `/files/` URL (Agnes result-URL
  expiry is undocumented). On Agnes failure it falls back to
  Pollinations (provider field says so; those images are ≤768px and
  carry a small logo).
- **Video jobs never block**: the POST returns a `job_id` as soon as
  the job exists; a background thread creates the Agnes task and polls
  it every ~5 s. Finished MP4s are downloaded into `/files/` storage
  and served from there.
- **Image to video** hosts the upload at `{PUBLIC_BASE_URL}/files/...`
  first, then calls Agnes in `mode: "keyframe"` with that URL as
  `first_frame` (Agnes cannot take base64 video inputs).
- **Job store** is an in-memory dict with write-through to
  `storage/jobs.json`; on restart, unfinished jobs resume polling the
  same Agnes `video_id`.
- **Guardrails**: max 1 active video job (429 otherwise), video
  creations paced ≥60 s apart (Agnes free ≈ 1 effective RPM), daily
  soft caps (400 images / 450 video-seconds), per-IP rate limit,
  prompt ≤ 2,000 chars, uploads JPEG/PNG/WebP ≤ 10 MB.
- **Cleanup**: uploads, results and finished job records older than
  `JOB_TTL_MINUTES` (default 60) are deleted — in-process every 10 min,
  at startup, or via `python cleanup.py` from cron.

## Environment variables

| Var | Required | Notes |
|---|---|---|
| `AGNES_API_KEY` | Yes | The owner's Agnes key. Render env ONLY — never in the repo or the frontend. |
| `ENGINE_API_KEY` | Yes | Random 64-hex key the editor sends as `X-API-Key`. |
| `PUBLIC_BASE_URL` | Yes | This service's own public URL, e.g. `https://opencut-ai-engine.onrender.com` (no trailing slash needed). |
| `ALLOWED_ORIGINS` | Yes | Comma-separated CORS allow-list: the OpenCut Studio site origin(s). |
| `JOB_TTL_MINUTES` | No | Default 60. |
| `DEFAULT_VIDEO_SECONDS` | No | Default 5 (allowed 4–12). |
| `DAILY_IMAGE_CAP` | No | Default 400. |
| `DAILY_VIDEO_SECONDS_CAP` | No | Default 450. |
| `POLLINATIONS_FALLBACK` | No | Default `true`. |

See `.env.example` for the full list including tuning knobs.

## Run locally

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill in the two keys
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 10000
```

## Tests

```bash
.venv/bin/pip install pytest httpx   # httpx is already a runtime dep
.venv/bin/python -m pytest tests/ -q
```

The suite mocks the entire Agnes HTTP layer (monkeypatched providers +
httpx MockTransport) — no real API calls, no real keys needed.

## Deploy (Render free tier)

1. Push this folder as a public repo on the owner's GitHub
   (`sani-deavloper`), same shape as `chunnu-media-engine`.
2. Render → New Web Service → Docker, free instance, Singapore.
3. Set the env vars above (`AGNES_API_KEY`, `ENGINE_API_KEY`,
   `PUBLIC_BASE_URL` = the new service URL, `ALLOWED_ORIGINS` = the
   OpenCut Studio Hostinger origin).
4. Health check path: `/health`. Add the service to the daytime
   keep-alive ping list (free instances spin down after ~15 min idle;
   the editor's first call may take up to a minute while it wakes).

## Frontend wiring

The editor's AI panels need exactly two config values:

- `AI_ENGINE_BASE_URL` = the engine's public base URL (`PUBLIC_BASE_URL`).
- `AI_ENGINE_API_KEY` = the same value as the engine's `ENGINE_API_KEY`
  env var, sent as the `X-API-Key` header. (The editor is a static
  site, so this key is visible in page source — accepted trade-off,
  same as ChunnuTools; the engine guardrails above are the protection.)
