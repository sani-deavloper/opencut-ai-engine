"""AI Auto Edit plan validation.

The Gemini text model proposes an edit plan as JSON; NOTHING it returns
is trusted. This module is the strict gate between the model and the
editor: only whitelisted action types survive, enum fields must match
the editor's real capabilities (the filter preset ids and transition
presentations below mirror the app — keep them in sync with
app/src/features/effects/utils/filter-presets.ts and the editor's
transition registry), numbers are clamped to safe ranges, and targets
must reference clips that actually exist in the submitted project
summary. Anything else is dropped, never "fixed up" into a new action.
"""
import json
import math

# Real filter preset ids from the editor's Filters panel.
FILTER_PRESET_IDS = {
    "vivid",
    "cinematic",
    "soft",
    "vintage",
    "retro-fade",
    "golden-hour",
    "bw",
    "bw-contrast",
    "sepia",
    "warm",
    "warm-vivid",
    "cool",
    "cool-blue",
    "vivid-plus",
    "pop",
}

# Real built-in transition presentation ids (editor transition registry).
TRANSITION_IDS = {
    "fade",
    "dissolve",
    "wipe",
    "slide",
    "flip",
    "iris",
    "clockWipe",
    "blurDissolve",
    "dipToColorDissolve",
    "smoothCut",
    "sparkles",
    "glitch",
    "pixelate",
}

TEXT_POSITIONS = {"top", "center", "bottom"}
CANVAS_RATIOS = {"16:9", "9:16", "1:1", "4:3"}

MAX_ACTIONS = 20
MAX_NOTES = 10
MAX_TEXT_CHARS = 200
MAX_NOTE_CHARS = 300

SYSTEM_INSTRUCTION = """You are the planning brain of OpenCut Studio's "AI Auto Edit" feature. You translate a user's plain-language editing request into a JSON edit plan for a real video editor. You never edit anything yourself — you only plan.

Return ONLY a JSON object of exactly this shape, with no markdown fences and no extra text:
{"actions": [...], "notes": [...]}

Every action MUST be one of these whitelisted types — never invent other action types, parameters, preset names or transition names:

1. {"type":"apply_filter","target":"all" or a clip id,"preset":PRESET}
   PRESET is one of: vivid, cinematic, soft, vintage, retro-fade, golden-hour, bw, bw-contrast, sepia, warm, warm-vivid, cool, cool-blue, vivid-plus, pop.
2. {"type":"add_text","text":"...","position":"top"|"center"|"bottom","startSec":number,"durationSec":number}
3. {"type":"add_transition","transition":TRANSITION,"between":"all"}
   TRANSITION is one of: fade, dissolve, wipe, slide, flip, iris, clockWipe, blurDissolve, dipToColorDissolve, smoothCut, sparkles, glitch, pixelate. Transitions can only be added between all adjacent clips.
4. {"type":"set_speed","target":"all" or a clip id,"speed":number} — playback speed multiplier, sensible range 0.25 to 4.
5. {"type":"set_volume","target":"all" or a clip id,"volume":number} — 0 (mute) to 1 (full).
6. {"type":"trim","target":a clip id,"startSec":number,"endSec":number} — keep only that range of the clip.
7. {"type":"set_canvas","ratio":"16:9"|"9:16"|"1:1"|"4:3"}

Rules:
- "target":"all" means every clip. Otherwise use an exact clip id from the project summary — never make up ids.
- Anything the user asks for that is NOT covered by the whitelist (for example captions/subtitles, cutting or deleting clips, reordering clips, music, stickers, animations, zoom effects, color-picker adjustments) must NOT become an action. Instead add one short plain-language line to "notes" saying that part is not supported yet, in the user's language when obvious.
- Keep numbers realistic: seconds within the clips' durations, text duration 2–10 seconds.
- If the request needs no actions, return an empty actions list and explain why in notes.
"""


def _num(value, default=None):
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _clean_target(value, clip_ids: set) -> str | None:
    if value == "all":
        return "all"
    if isinstance(value, str) and value in clip_ids:
        return value
    return None


def validate_plan(raw: object, project: dict | None) -> dict:
    """Validate a decoded model plan. Returns {"actions": [...], "notes": [...]}."""
    if not isinstance(raw, dict):
        return {"actions": [], "notes": []}

    clips = []
    if isinstance(project, dict) and isinstance(project.get("clips"), list):
        clips = [c for c in project["clips"] if isinstance(c, dict)]
    clip_ids = {str(c.get("id")) for c in clips if c.get("id") is not None}
    durations = {
        str(c.get("id")): _num(c.get("durationSec"), 0.0) or 0.0
        for c in clips
        if c.get("id") is not None
    }

    actions: list[dict] = []
    raw_actions = raw.get("actions")
    if isinstance(raw_actions, list):
        for entry in raw_actions:
            if len(actions) >= MAX_ACTIONS:
                break
            if not isinstance(entry, dict):
                continue
            kind = entry.get("type")

            if kind == "apply_filter":
                preset = entry.get("preset")
                target = _clean_target(entry.get("target"), clip_ids)
                if preset in FILTER_PRESET_IDS and target is not None:
                    actions.append(
                        {"type": "apply_filter", "target": target, "preset": preset}
                    )

            elif kind == "add_text":
                text = entry.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                position = entry.get("position")
                if position not in TEXT_POSITIONS:
                    position = "center"
                start = _clamp(_num(entry.get("startSec"), 0.0), 0.0, 36000.0)
                duration = _clamp(_num(entry.get("durationSec"), 4.0), 1.0, 30.0)
                actions.append(
                    {
                        "type": "add_text",
                        "text": text.strip()[:MAX_TEXT_CHARS],
                        "position": position,
                        "startSec": start,
                        "durationSec": duration,
                    }
                )

            elif kind == "add_transition":
                transition = entry.get("transition")
                if transition in TRANSITION_IDS:
                    actions.append(
                        {"type": "add_transition", "transition": transition, "between": "all"}
                    )

            elif kind == "set_speed":
                target = _clean_target(entry.get("target"), clip_ids)
                speed = _num(entry.get("speed"))
                if target is not None and speed is not None:
                    actions.append(
                        {
                            "type": "set_speed",
                            "target": target,
                            "speed": _clamp(speed, 0.25, 4.0),
                        }
                    )

            elif kind == "set_volume":
                target = _clean_target(entry.get("target"), clip_ids)
                volume = _num(entry.get("volume"))
                if target is not None and volume is not None:
                    actions.append(
                        {
                            "type": "set_volume",
                            "target": target,
                            "volume": _clamp(volume, 0.0, 1.0),
                        }
                    )

            elif kind == "trim":
                target = entry.get("target")
                if not (isinstance(target, str) and target in clip_ids):
                    continue
                start = _num(entry.get("startSec"))
                end = _num(entry.get("endSec"))
                if start is None or end is None:
                    continue
                start = max(0.0, start)
                limit = durations.get(target, 0.0)
                if limit > 0:
                    end = min(end, limit)
                if end <= start:
                    continue
                actions.append(
                    {"type": "trim", "target": target, "startSec": start, "endSec": end}
                )

            elif kind == "set_canvas":
                ratio = entry.get("ratio")
                if ratio in CANVAS_RATIOS:
                    actions.append({"type": "set_canvas", "ratio": ratio})

            # Unknown action types are dropped on purpose — the editor
            # must never receive an action it cannot really execute.

    notes: list[str] = []
    raw_notes = raw.get("notes")
    if isinstance(raw_notes, list):
        for note in raw_notes:
            if len(notes) >= MAX_NOTES:
                break
            if isinstance(note, str) and note.strip():
                notes.append(note.strip()[:MAX_NOTE_CHARS])

    return {"actions": actions, "notes": notes}


def parse_plan_text(text: str, project: dict | None) -> dict:
    """Parse the model's raw text output (tolerating stray code fences)
    and validate it. Raises ValueError when no JSON object is present."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        # Strip a markdown fence the model added despite instructions.
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("The AI returned no plan. Please try again.")
    try:
        decoded = json.loads(cleaned[start : end + 1])
    except ValueError as exc:
        raise ValueError("The AI returned an unreadable plan. Please try again.") from exc
    return validate_plan(decoded, project)
