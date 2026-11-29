"""TTS endpoint tests — Edge TTS synthesis is monkeypatched (no real
Microsoft calls); chunking is tested for real against the provider's
split_text. ffmpeg concat is exercised with tiny generated MP3 frames
when ffmpeg is available.
"""
import shutil
import subprocess

import pytest

from app import config
from app.providers import tts

from conftest import KEY

FAKE_MP3 = b"ID3" + b"\x00" * 64


def _fake_synthesize_factory(seen):
    def _fake(text, voice, rate, dest):
        seen.update(text=text, voice=voice, rate=rate)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(FAKE_MP3)
        return 1

    return _fake


# ---------------------------------------------------------------------------
# Voices endpoint + auth
# ---------------------------------------------------------------------------
def test_tts_endpoints_require_auth(client):
    assert client.get("/tts/voices").status_code == 401
    assert client.post("/tts", json={"text": "hello"}).status_code == 401
    wrong = client.get("/tts/voices", headers={"X-API-Key": "nope"})
    assert wrong.status_code == 401


def test_tts_voices_list_is_curated_and_verified(client):
    resp = client.get("/tts/voices", headers=KEY)
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["provider"] == "edge-tts"
    ids = [voice["id"] for voice in body["voices"]]
    # Hindi first, then Indian / US / British English (ids verified
    # against Microsoft's live voice list on 2026-11-29).
    assert ids[0] == "hi-IN-SwaraNeural"
    for expected in (
        "hi-IN-MadhurNeural",
        "en-IN-NeerjaNeural",
        "en-IN-PrabhatNeural",
        "en-US-JennyNeural",
        "en-US-GuyNeural",
        "en-GB-SoniaNeural",
        "en-GB-RyanNeural",
    ):
        assert expected in ids
    for voice in body["voices"]:
        assert voice["label"] and voice["language"] and voice["gender"]


# ---------------------------------------------------------------------------
# POST /tts validation + happy path
# ---------------------------------------------------------------------------
def test_tts_happy_path_returns_hosted_mp3(client, monkeypatch):
    seen = {}
    monkeypatch.setattr(tts, "synthesize_to_file", _fake_synthesize_factory(seen))

    resp = client.post(
        "/tts",
        json={"text": "Namaste duniya.", "voice": "hi-IN-MadhurNeural", "rate": "+10%"},
        headers=KEY,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["provider"] == "edge-tts"
    assert body["voice"] == "hi-IN-MadhurNeural"
    assert body["result_url"].startswith("https://engine.example.com/files/")
    assert body["result_url"].endswith(".mp3")
    assert seen == {"text": "Namaste duniya.", "voice": "hi-IN-MadhurNeural", "rate": "+10%"}

    # The result is actually served by /files/.
    name = body["result_url"].rsplit("/", 1)[-1]
    served = client.get(f"/files/{name}")
    assert served.status_code == 200
    assert served.content == FAKE_MP3


def test_tts_defaults_voice_and_rate(client, monkeypatch):
    seen = {}
    monkeypatch.setattr(tts, "synthesize_to_file", _fake_synthesize_factory(seen))
    resp = client.post("/tts", json={"text": "Hello."}, headers=KEY)
    assert resp.status_code == 200
    assert seen["voice"] == tts.DEFAULT_VOICE
    assert seen["rate"] == "+0%"


def test_tts_rejects_empty_text(client):
    resp = client.post("/tts", json={"text": "   "}, headers=KEY)
    assert resp.status_code == 400
    assert resp.json()["success"] is False


def test_tts_rejects_unknown_voice(client):
    resp = client.post(
        "/tts", json={"text": "hi", "voice": "xx-XX-NopeNeural"}, headers=KEY
    )
    assert resp.status_code == 400


def test_tts_rejects_bad_rate(client):
    for bad in ("fast", "10%", "+200%", "-99%"):
        resp = client.post("/tts", json={"text": "hi", "rate": bad}, headers=KEY)
        assert resp.status_code == 400, bad


def test_tts_rejects_overlong_text(client, monkeypatch):
    monkeypatch.setattr(config, "TTS_MAX_CHARS", 10)
    resp = client.post("/tts", json={"text": "x" * 11}, headers=KEY)
    assert resp.status_code == 400


def test_tts_provider_failure_is_502(client, monkeypatch):
    def _boom(text, voice, rate, dest):
        raise tts.TtsError("speech backend exploded")

    monkeypatch.setattr(tts, "synthesize_to_file", _boom)
    resp = client.post("/tts", json={"text": "hello"}, headers=KEY)
    assert resp.status_code == 502
    assert "exploded" in resp.json()["error"]


# ---------------------------------------------------------------------------
# Chunking (split_text) — real provider code
# ---------------------------------------------------------------------------
def test_split_text_short_text_single_chunk():
    assert tts.split_text("Ek chhota vakya hai.", max_chars=1800) == ["Ek chhota vakya hai."]


def test_split_text_respects_limit_and_preserves_content():
    text = " ".join(f"Vakya number {i} hai." for i in range(200))
    chunks = tts.split_text(text, max_chars=200)
    assert len(chunks) > 5
    assert all(len(chunk) <= 200 for chunk in chunks)
    assert " ".join(chunks) == text


def test_split_text_handles_devanagari_danda():
    text = "यह पहला वाक्य है। यह दूसरा वाक्य है। यह तीसरा वाक्य है।"
    chunks = tts.split_text(text, max_chars=25)
    assert all(len(chunk) <= 25 for chunk in chunks)
    assert " ".join(chunks) == text


def test_split_text_hard_splits_overlong_sentence():
    text = " ".join(["lamba"] * 500)  # one sentence, no terminators
    chunks = tts.split_text(text, max_chars=100)
    assert all(len(chunk) <= 100 for chunk in chunks)
    assert " ".join(chunks) == text


def test_split_text_5000_words_produces_many_chunks():
    text = " ".join(f"word{i}" for i in range(5000))
    chunks = tts.split_text(text, max_chars=config.TTS_CHUNK_CHARS)
    assert len(chunks) >= 10
    assert all(len(chunk) <= config.TTS_CHUNK_CHARS for chunk in chunks)


def test_normalize_rate():
    assert tts.normalize_rate(None) == "+0%"
    assert tts.normalize_rate("") == "+0%"
    assert tts.normalize_rate("+10%") == "+10%"
    assert tts.normalize_rate("-5%") == "-5%"
    assert tts.normalize_rate("+0%") == "+0%"
    for bad in ("10%", "fast", "+101%", "-51%", "+1000%"):
        with pytest.raises(ValueError):
            tts.normalize_rate(bad)


# ---------------------------------------------------------------------------
# synthesize_to_file with a fake chunk synthesizer (real concat)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_synthesize_to_file_joins_chunks(tmp_path, monkeypatch):
    # Build two tiny REAL mp3 chunks with ffmpeg's sine source, then let
    # the provider's own chunking + concat produce one file.
    chunk_files = []
    for index, freq in enumerate((440, 660)):
        path = tmp_path / f"src-{index}.mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
             "-i", f"sine=frequency={freq}:duration=0.2", str(path)],
            check=True,
        )
        chunk_files.append(path)

    async def _fake_chunk(text, voice, rate, dest):
        index = int(dest.stem.split("-")[-1])
        dest.write_bytes(chunk_files[index].read_bytes())

    monkeypatch.setattr(tts, "_synthesize_chunk", _fake_chunk)
    monkeypatch.setattr(config, "TTS_CHUNK_CHARS", 25)

    dest = tmp_path / "out" / "speech.mp3"
    chunks = tts.synthesize_to_file(
        "Pehla vakya yahan hai. Dusra vakya wahan hai.", "hi-IN-SwaraNeural", "+0%", dest
    )
    assert chunks == 2
    assert dest.is_file() and dest.stat().st_size > 0
    probe = subprocess.run(
        ["ffprobe", "-hide_banner", "-show_entries", "format=duration", "-of", "csv=p=0",
         str(dest)],
        capture_output=True, text=True,
    )
    assert float(probe.stdout.strip()) > 0.3  # both 0.2s parts are in
