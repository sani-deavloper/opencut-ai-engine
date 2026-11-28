"""Video provider fallback chain: Agnes -> Gemini Veo -> Pollinations.

Phase 2 (A2): a job whose provider queue is busy or fails must move to
the next configured provider instead of dying; the job status names
the provider that produced the video; a job that exhausts the chain
fails with the real provider error text.
"""
import json

import httpx
import pytest

from app import config, jobs
from app.providers import agnes, gemini, pollinations

from conftest import KEY, wait_for_status


def _enable_gemini(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-gemini-key-not-real")


def _enable_pollinations(monkeypatch):
    monkeypatch.setattr(config, "POLLINATIONS_API_KEY", "test-pollinations-key")


def _mock_veo_success(monkeypatch, order: list, payload=b"VEOMP4"):
    def create(prompt, seconds, aspect_ratio, image_bytes=None, image_mime=None):
        order.append("veo-create")
        return "operations/veo-1"

    def poll(operation_name):
        order.append("veo-poll")
        assert operation_name == "operations/veo-1"
        return {"status": "completed", "url": "https://veo.example/v.mp4", "error": None}

    monkeypatch.setattr(gemini, "create_video_operation", create)
    monkeypatch.setattr(gemini, "poll_video_operation", poll)
    monkeypatch.setattr(gemini, "fetch_video_bytes", lambda uri: payload)


def test_queue_full_agnes_falls_back_to_veo(client, monkeypatch):
    _enable_gemini(monkeypatch)
    monkeypatch.setattr(config, "VIDEO_QUEUE_RETRY_SECONDS", 0.05)
    monkeypatch.setattr(config, "VIDEO_QUEUE_BUDGET_SECONDS", 60)
    # Agnes's share of the queue budget is zero: one queue-full answer
    # exhausts it and the chain must move on instead of waiting 15 min.
    monkeypatch.setattr(config, "VIDEO_AGNES_QUEUE_BUDGET_SECONDS", 0)

    order = []

    def agnes_create(prompt, seconds, aspect_ratio, mode="text", first_frame=None):
        order.append("agnes-create")
        raise agnes.AgnesQueueFull("queue full")

    monkeypatch.setattr(agnes, "create_video", agnes_create)
    _mock_veo_success(monkeypatch, order)

    resp = client.post("/text-to-video", json={"prompt": "a rocket launch"}, headers=KEY)
    assert resp.status_code == 200
    job_id = resp.json()["job_id"]

    done = wait_for_status(client, job_id, "done")
    assert done["provider"] == "gemini-veo"
    assert done["message"] is None
    assert done["error"] is None
    assert done["result_url"].endswith(".mp4")
    # Order: Agnes was tried first, Veo produced the video.
    assert order[0] == "agnes-create"
    assert "veo-create" in order
    name = done["result_url"].rsplit("/", 1)[1]
    served = client.get(f"/files/{name}")
    assert served.status_code == 200
    assert served.content == b"VEOMP4"


def test_agnes_hard_error_falls_back_to_veo(client, monkeypatch):
    _enable_gemini(monkeypatch)

    def agnes_create(prompt, seconds, aspect_ratio, mode="text", first_frame=None):
        raise agnes.AgnesError("Video creation failed (HTTP 400): bad size")

    monkeypatch.setattr(agnes, "create_video", agnes_create)
    _mock_veo_success(monkeypatch, [])

    resp = client.post("/text-to-video", json={"prompt": "a rocket launch"}, headers=KEY)
    job_id = resp.json()["job_id"]
    done = wait_for_status(client, job_id, "done")
    assert done["provider"] == "gemini-veo"


def test_agnes_generation_failure_falls_back_to_veo(client, monkeypatch):
    _enable_gemini(monkeypatch)
    monkeypatch.setattr(agnes, "create_video", lambda **kw: "vid-doomed")
    monkeypatch.setattr(
        agnes,
        "poll_video",
        lambda video_id: {"status": "failed", "url": None, "error": "Agnes render died."},
    )
    _mock_veo_success(monkeypatch, [])

    resp = client.post("/text-to-video", json={"prompt": "a rocket launch"}, headers=KEY)
    job_id = resp.json()["job_id"]
    done = wait_for_status(client, job_id, "done")
    assert done["provider"] == "gemini-veo"


def test_veo_failure_falls_back_to_pollinations(client, monkeypatch):
    _enable_gemini(monkeypatch)
    _enable_pollinations(monkeypatch)

    def agnes_create(prompt, seconds, aspect_ratio, mode="text", first_frame=None):
        raise agnes.AgnesError("Agnes broke.")

    monkeypatch.setattr(agnes, "create_video", agnes_create)

    def veo_create(prompt, seconds, aspect_ratio, image_bytes=None, image_mime=None):
        raise gemini.GeminiError("Gemini video creation failed (HTTP 429): quota.")

    monkeypatch.setattr(gemini, "create_video_operation", veo_create)
    monkeypatch.setattr(
        pollinations,
        "generate_video",
        lambda prompt, seconds, aspect_ratio, image_url=None: b"POLLMP4",
    )

    resp = client.post("/text-to-video", json={"prompt": "a rocket launch"}, headers=KEY)
    job_id = resp.json()["job_id"]
    done = wait_for_status(client, job_id, "done")
    assert done["provider"] == "pollinations"
    name = done["result_url"].rsplit("/", 1)[1]
    assert client.get(f"/files/{name}").content == b"POLLMP4"


def test_all_providers_fail_with_real_error_text(client, monkeypatch):
    _enable_gemini(monkeypatch)
    _enable_pollinations(monkeypatch)

    def agnes_create(prompt, seconds, aspect_ratio, mode="text", first_frame=None):
        raise agnes.AgnesError("Agnes broke.")

    monkeypatch.setattr(agnes, "create_video", agnes_create)

    def veo_create(prompt, seconds, aspect_ratio, image_bytes=None, image_mime=None):
        raise gemini.GeminiError("Veo quota exhausted.")

    monkeypatch.setattr(gemini, "create_video_operation", veo_create)

    def pollinations_video(prompt, seconds, aspect_ratio, image_url=None):
        raise pollinations.PollinationsError("Pollinations is down.")

    monkeypatch.setattr(pollinations, "generate_video", pollinations_video)

    resp = client.post("/text-to-video", json={"prompt": "a rocket launch"}, headers=KEY)
    job_id = resp.json()["job_id"]
    failed = wait_for_status(client, job_id, "error")
    # Every provider's real error text is carried, and the status names
    # the last provider attempted.
    assert "Agnes broke." in failed["error"]
    assert "Veo quota exhausted." in failed["error"]
    assert "Pollinations is down." in failed["error"]
    assert failed["provider"] == "pollinations"


def test_unconfigured_providers_are_skipped(client, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(config, "POLLINATIONS_API_KEY", "")
    pollinations_calls = {"count": 0}

    def agnes_create(prompt, seconds, aspect_ratio, mode="text", first_frame=None):
        raise agnes.AgnesError("Video creation failed (HTTP 400).")

    monkeypatch.setattr(agnes, "create_video", agnes_create)
    monkeypatch.setattr(
        pollinations,
        "generate_video",
        lambda **kw: pollinations_calls.__setitem__(
            "count", pollinations_calls["count"] + 1
        ),
    )

    resp = client.post("/text-to-video", json={"prompt": "a rocket launch"}, headers=KEY)
    job_id = resp.json()["job_id"]
    failed = wait_for_status(client, job_id, "error")
    # Single attempted provider -> its error text verbatim, and the
    # unconfigured Pollinations step never ran.
    assert failed["error"] == "Video creation failed (HTTP 400)."
    assert failed["provider"] == "agnes"
    assert pollinations_calls["count"] == 0


def test_status_reports_agnes_provider_on_success(client, monkeypatch):
    from test_engine import fake_download_factory
    from app import storage

    monkeypatch.setattr(agnes, "create_video", lambda **kw: "vid-1")
    monkeypatch.setattr(
        agnes,
        "poll_video",
        lambda video_id: {
            "status": "completed",
            "url": "https://cdn.example/out.mp4",
            "error": None,
        },
    )
    monkeypatch.setattr(storage, "download_to_file", fake_download_factory(b"MP4DATA"))

    resp = client.post("/text-to-video", json={"prompt": "a rocket launch"}, headers=KEY)
    job_id = resp.json()["job_id"]
    done = wait_for_status(client, job_id, "done")
    assert done["provider"] == "agnes"


# ---------------------------------------------------------------------------
# Veo provider units
# ---------------------------------------------------------------------------
def test_veo_duration_snapping():
    assert gemini.veo_duration(4) == 4
    assert gemini.veo_duration(5) == 6  # nearest, ties go up
    assert gemini.veo_duration(6) == 6
    assert gemini.veo_duration(7) == 8
    assert gemini.veo_duration(8) == 8
    assert gemini.veo_duration(10) == 8
    assert gemini.veo_duration(12) == 8


def test_veo_payload_shape():
    payload = gemini.build_video_payload("waves", 5, "9:16")
    assert payload["instances"] == [{"prompt": "waves"}]
    assert payload["parameters"] == {"aspectRatio": "9:16", "durationSeconds": 6}

    with_image = gemini.build_video_payload(
        "waves", 8, "1:1", image_bytes=b"\x89PNG", image_mime="image/png"
    )
    instance = with_image["instances"][0]
    assert instance["image"]["mimeType"] == "image/png"
    assert instance["image"]["bytesBase64Encoded"]
    # Unsupported ratio snaps to 16:9.
    assert with_image["parameters"]["aspectRatio"] == "16:9"


def test_veo_create_poll_download_via_mock_transport(monkeypatch):
    _enable_gemini(monkeypatch)
    seen = {}

    def handler(request):
        seen.setdefault("paths", []).append(request.url.path)
        if request.url.path.endswith(":predictLongRunning"):
            assert request.headers.get("x-goog-api-key") == "test-gemini-key-not-real"
            body = json.loads(request.content)
            assert body["parameters"]["durationSeconds"] == 6
            return httpx.Response(200, json={"name": "operations/veo-9"})
        if request.url.path == "/v1beta/operations/veo-9":
            return httpx.Response(
                200,
                json={
                    "name": "operations/veo-9",
                    "done": True,
                    "response": {
                        "generateVideoResponse": {
                            "generatedSamples": [
                                {"video": {"uri": "https://veo.example/dl/v.mp4"}}
                            ]
                        }
                    },
                },
            )
        if request.url.path == "/dl/v.mp4":
            assert request.headers.get("x-goog-api-key") == "test-gemini-key-not-real"
            return httpx.Response(200, content=b"VEOBYTES")
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    operation = gemini.create_video_operation("storm", 5, "16:9", client=client)
    assert operation == "operations/veo-9"
    result = gemini.poll_video_operation(operation, client=client)
    assert result["status"] == "completed"
    assert result["url"] == "https://veo.example/dl/v.mp4"
    assert gemini.fetch_video_bytes(result["url"], client=client) == b"VEOBYTES"


def test_veo_poll_error_surfaces_provider_text(monkeypatch):
    _enable_gemini(monkeypatch)

    def handler(request):
        return httpx.Response(
            200,
            json={
                "name": "operations/veo-2",
                "done": True,
                "error": {"code": 3, "message": "prompt blocked by safety filters"},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = gemini.poll_video_operation("operations/veo-2", client=client)
    assert result["status"] == "failed"
    assert result["error"] == "prompt blocked by safety filters"


def test_veo_without_key_is_not_configured(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    assert gemini.is_configured() is False
    with pytest.raises(gemini.GeminiNotConfigured):
        gemini.create_video_operation("storm", 5, "16:9")


# ---------------------------------------------------------------------------
# Pollinations video units
# ---------------------------------------------------------------------------
def test_pollinations_video_url_shape(monkeypatch):
    _enable_pollinations(monkeypatch)
    monkeypatch.setattr(config, "POLLINATIONS_VIDEO_MODEL", "veo")
    url = pollinations.build_video_url("a red kite", 8, "9:16")
    assert url.startswith("https://gen.pollinations.ai/video/a%20red%20kite?")
    assert "model=veo" in url
    assert "duration=8" in url
    assert "aspectRatio=9%3A16" in url

    with_image = pollinations.build_video_url(
        "make it move", 5, "16:9", image_url="https://engine.example.com/files/a.jpg"
    )
    assert "image%5B0%5D=" in with_image


def test_pollinations_video_via_mock_transport(monkeypatch):
    _enable_pollinations(monkeypatch)

    def handler(request):
        assert request.headers.get("authorization") == "Bearer test-pollinations-key"
        return httpx.Response(200, content=b"POLLBYTES", headers={"content-type": "video/mp4"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert pollinations.generate_video("storm", 5, "16:9", client=client) == b"POLLBYTES"


def test_pollinations_video_error_carries_provider_text(monkeypatch):
    _enable_pollinations(monkeypatch)

    def handler(request):
        return httpx.Response(402, json={"error": {"message": "insufficient pollen"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(pollinations.PollinationsError) as excinfo:
        pollinations.generate_video("storm", 5, "16:9", client=client)
    assert "insufficient pollen" in str(excinfo.value)
    assert "HTTP 402" in str(excinfo.value)


def test_pollinations_video_without_key_raises(monkeypatch):
    monkeypatch.setattr(config, "POLLINATIONS_API_KEY", "")
    assert pollinations.video_configured() is False
    with pytest.raises(pollinations.PollinationsError):
        pollinations.generate_video("storm", 5, "16:9")
