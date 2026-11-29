"""Text-to-speech provider — Microsoft Edge TTS via the open-source
`edge-tts` package (no API key, no account; the same free route used by
MoneyPrinterTurbo and similar open-source tools).

Voice ids below were verified against Microsoft's live voice list
(GET https://speech.platform.bing.com/consumer/speech/synthesize/
readaloud/voices/list) on 2026-11-29 — every id here exists.

Long texts: Edge TTS accepts only a few hundred words per request, so
the text is split into <= TTS_CHUNK_CHARS chunks on sentence boundaries,
each chunk is synthesised to its own MP3, and ffmpeg concatenates the
chunks into ONE mp3 (the engine image ships ffmpeg for this).
"""
import asyncio
import re
import subprocess
import tempfile
from pathlib import Path

from .. import config


class TtsError(Exception):
    """Raised when speech synthesis fails (provider/ffmpeg problem)."""


# Curated voices: Hindi first (the owner's audience), then Indian
# English, US English and British English. `id` values are the exact
# ShortName values from Microsoft's voice list.
VOICES: list[dict] = [
    {"id": "hi-IN-SwaraNeural", "label": "Hindi (India) — Swara", "language": "Hindi", "gender": "Female"},
    {"id": "hi-IN-MadhurNeural", "label": "Hindi (India) — Madhur", "language": "Hindi", "gender": "Male"},
    {"id": "en-IN-NeerjaNeural", "label": "English (India) — Neerja", "language": "English (India)", "gender": "Female"},
    {"id": "en-IN-NeerjaExpressiveNeural", "label": "English (India) — Neerja Expressive", "language": "English (India)", "gender": "Female"},
    {"id": "en-IN-PrabhatNeural", "label": "English (India) — Prabhat", "language": "English (India)", "gender": "Male"},
    {"id": "en-US-JennyNeural", "label": "English (US) — Jenny", "language": "English (US)", "gender": "Female"},
    {"id": "en-US-GuyNeural", "label": "English (US) — Guy", "language": "English (US)", "gender": "Male"},
    {"id": "en-GB-SoniaNeural", "label": "English (UK) — Sonia", "language": "English (UK)", "gender": "Female"},
    {"id": "en-GB-RyanNeural", "label": "English (UK) — Ryan", "language": "English (UK)", "gender": "Male"},
    {"id": "en-GB-LibbyNeural", "label": "English (UK) — Libby", "language": "English (UK)", "gender": "Female"},
]

VOICE_IDS = {voice["id"] for voice in VOICES}
DEFAULT_VOICE = "hi-IN-SwaraNeural"

_RATE_RE = re.compile(r"^([+-])(\d{1,3})%$")

# Sentence terminators: Latin full stop / ! / ? plus the Devanagari
# danda (।) and double danda (॥), and newlines.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।॥\n])\s+")


def is_valid_voice(voice: str) -> bool:
    return voice in VOICE_IDS


def normalize_rate(rate: str | None) -> str:
    """Validate an edge-tts rate string like '+10%' / '-5%'.

    Returns the canonical rate ('+0%' when unset). Raises ValueError
    for malformed or out-of-range values.
    """
    if rate is None or rate == "":
        return "+0%"
    match = _RATE_RE.match(rate.strip())
    if not match:
        raise ValueError("Rate must look like '+10%' or '-5%'.")
    value = int(match.group(2)) * (1 if match.group(1) == "+" else -1)
    if value < -50 or value > 100:
        raise ValueError("Rate must be between -50% and +100%.")
    return f"{value:+d}%"


def split_text(text: str, max_chars: int | None = None) -> list[str]:
    """Split `text` into chunks of at most `max_chars` characters.

    Splits on sentence boundaries first; a single sentence longer than
    the limit is hard-split on word boundaries. The concatenation of
    the chunks preserves every non-whitespace character of the input.
    """
    limit = max_chars if max_chars and max_chars > 0 else config.TTS_CHUNK_CHARS
    cleaned = (text or "").strip()
    if not cleaned:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            # Flush what we have, then hard-split the long sentence on
            # word boundaries (and by raw length as a last resort).
            if current:
                chunks.append(current)
                current = ""
            piece = ""
            for word in sentence.split(" "):
                if len(word) > limit:
                    if piece:
                        chunks.append(piece)
                        piece = ""
                    for i in range(0, len(word), limit):
                        chunks.append(word[i : i + limit])
                    continue
                candidate = f"{piece} {word}".strip() if piece else word
                if len(candidate) <= limit:
                    piece = candidate
                else:
                    chunks.append(piece)
                    piece = word
            if piece:
                chunks.append(piece)
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= limit:
            current = candidate
        else:
            chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


async def _synthesize_chunk(text: str, voice: str, rate: str, dest: Path) -> None:
    """Synthesise one chunk to `dest` with edge-tts (monkeypatched in tests)."""
    import edge_tts  # local import: keeps module import cheap and test-friendly

    kwargs: dict = {}
    if config.TTS_PROXY:
        kwargs["proxy"] = config.TTS_PROXY
    communicate = edge_tts.Communicate(text, voice, rate=rate, **kwargs)
    await communicate.save(str(dest))


def _concat_mp3s(chunk_paths: list[Path], dest: Path) -> None:
    """Concatenate MP3 chunks into one file with ffmpeg.

    All chunks come from the same encoder settings, so stream-copy
    concat works; fall back to a re-encode if it ever fails.
    """
    if len(chunk_paths) == 1:
        dest.write_bytes(chunk_paths[0].read_bytes())
        return
    # The concat demuxer resolves relative names against the LIST file's
    # directory, so the list must live beside the chunks (not beside the
    # destination) and carry absolute paths.
    list_file = chunk_paths[0].parent / "concat.txt"
    list_file.write_text(
        "".join(f"file '{path}'\n" for path in chunk_paths), encoding="utf-8"
    )
    base_cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat",
                "-safe", "0", "-i", str(list_file)]
    result = subprocess.run(
        base_cmd + ["-c", "copy", str(dest)], capture_output=True, text=True, timeout=300
    )
    if result.returncode != 0 or not dest.is_file():
        result = subprocess.run(
            base_cmd + ["-c:a", "libmp3lame", "-q:a", "4", str(dest)],
            capture_output=True, text=True, timeout=300,
        )
    if result.returncode != 0 or not dest.is_file():
        raise TtsError(f"ffmpeg failed to join the speech parts: {result.stderr.strip()[:300]}")


def synthesize_to_file(text: str, voice: str, rate: str, dest: Path) -> int:
    """Synthesise `text` (any length) into ONE mp3 at `dest`.

    Returns the number of chunks the text was split into. Raises
    TtsError on any provider/ffmpeg failure.
    """
    chunks = split_text(text)
    if not chunks:
        raise TtsError("Nothing to synthesise: the text is empty.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="tts-chunks-") as tmp:
            tmp_dir = Path(tmp)
            chunk_paths: list[Path] = []
            for index, chunk in enumerate(chunks):
                chunk_path = tmp_dir / f"chunk-{index:04d}.mp3"
                asyncio.run(_synthesize_chunk(chunk, voice, rate, chunk_path))
                if not chunk_path.is_file() or chunk_path.stat().st_size == 0:
                    raise TtsError("The speech service returned an empty audio part.")
                chunk_paths.append(chunk_path)
            _concat_mp3s(chunk_paths, dest)
    except TtsError:
        raise
    except Exception as exc:  # edge-tts / network / ffmpeg OS errors
        raise TtsError(f"Speech synthesis failed: {exc}") from exc
    return len(chunks)
