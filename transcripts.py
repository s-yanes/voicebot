"""Write the stereo recording, timestamped transcript and local call data."""

import json
import logging
import shutil
import time
from itertools import pairwise
from pathlib import Path
from statistics import median

log = logging.getLogger("patient")

# LiveKit labels the remote clinic as the user.
WHO = {"user": "AGENT", "assistant": "PATIENT"}

TOOL_NOTES = {
    "keep_listening": "(stays quiet and waits)",
    "end_call": "(ending call)",
    "send_dtmf_events": "(presses keys)",
}

ENDINGS = {
    "user_initiated": "patient hung up",
    "task_completed": "patient hung up",
    "participant_disconnected": "clinic hung up",
    "job_shutdown": "bot ended the call",
    "error": "error",
}


def stamp(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def rows_from_history(items, t0, barge_ins=()):
    """Time both speakers against the start of the recording."""
    rows = []
    for item in items:
        kind = getattr(item, "type", "")
        if kind == "function_call" and item.name in TOOL_NOTES:
            rows.append(
                {"t": item.created_at - t0, "who": "PATIENT", "text": TOOL_NOTES[item.name], "tool": True}
            )
            continue
        if kind != "message" or item.role not in WHO:
            continue
        text = (item.text_content or "").strip()
        if not text:
            continue
        m = item.metrics or {}
        started = m.get("started_speaking_at") or item.created_at
        row = {"t": started - t0, "who": WHO[item.role], "text": text}
        if m.get("stopped_speaking_at"):
            row["end"] = m["stopped_speaking_at"] - t0
        if item.role == "assistant":
            if m.get("e2e_latency"):
                row["latency"] = round(m["e2e_latency"], 2)
            if item.interrupted:
                row["cut_off"] = True
        rows.append(row)
    rows.sort(key=lambda r: r["t"])

    # Tag just the first patient reply after each interruption request.
    for attempt in barge_ins:
        for row in rows:
            if row["who"] == "PATIENT" and not row.get("tool") and 0 <= row["t"] - (attempt - t0) < 4:
                row["barge_in"] = True
                break
    return rows


def timing_summary(rows):
    lines = []
    ours = [r["latency"] for r in rows if r.get("latency")]
    if ours:
        lines.append(
            f"  patient reply latency: median {median(ours):.1f}s, slowest {max(ours):.1f}s ({len(ours)} turns)"
        )

    gaps = []
    spoken = [r for r in rows if not r.get("tool")]
    for prev, row in pairwise(spoken):
        if prev["who"] == "PATIENT" and row["who"] == "AGENT" and prev.get("end") is not None:
            gap = row["t"] - prev["end"]
            if gap > 0:
                gaps.append((gap, row["t"]))
    if gaps:
        worst, at = max(gaps)
        lines.append(
            f"  agent reply gap:       median {median(g for g, _ in gaps):.1f}s, slowest {worst:.1f}s at {stamp(at)}"
        )
    return lines


def render(call, rows, duration, ending, recording):
    name = Path(call.out).name
    head = [
        f"{name}",
        f"{call.title}  |  scenario: {call.scenario}  |  persona: {call.persona}",
        (
            f"placed {time.strftime('%Y-%m-%d %H:%M', time.localtime(call.placed_at))}"
            f"  |  length {stamp(duration)}  |  ended: {ending}"
        ),
    ]
    if recording:
        head.append(
            f"recording: {Path(recording).name}  (left channel = clinic agent, right channel = patient bot)"
        )
    if call.persona == "angry":
        head.append("Patient interruptions are intentional. Markers show attempts.")
    if call.error:
        head.append(f"ERROR: {call.error}")

    body = []
    for r in rows:
        text = r["text"]
        if r.get("barge_in"):
            text = "(attempted interruption) " + text
        if r.get("cut_off"):
            text += " (cut off)"
        speaker = r["who"]
        if r.get("tool"):
            speaker = "EVENT"
            if text in ("(hangs up)", "(ending call)"):
                text = "(end requested)"
        body.append(f"[{stamp(r['t'])}] {speaker + ':':<9}{text}")
    if not body:
        body.append("(no conversation was captured)")

    timing = timing_summary(rows)
    tail = ["", "timing"] + timing if timing else []
    return "\n".join(head + ["-" * 72] + body + tail) + "\n"


def mark_started(call):
    Path(call.out).parent.mkdir(parents=True, exist_ok=True)
    Path(call.out + ".inprogress").touch()


def _finish(call, ending, rows, text):
    Path(call.out + ".txt").write_text(text, encoding="utf-8")
    # Keep system messages and provider metadata out of the local result.
    result = {
        "call": {
            "scenario": call.scenario,
            "persona": call.persona,
            "placed_at": call.placed_at,
            "error": call.error,
        },
        "ending": ending,
        "turns": rows,
    }
    Path(call.out + ".json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def write_failed_call(call):
    _finish(call, "never connected", [], render(call, [], 0, "never connected", None))


def copy_recording(call, source):
    target = Path(call.out + ".ogg")
    if source and Path(source).is_file() and Path(source).stat().st_size:
        tmp = Path(call.out + ".ogg.part")
        shutil.copyfile(source, tmp)
        tmp.replace(target)
    return str(target) if target.is_file() and target.stat().st_size else None


def write_call_files(call, report, *, history=None, audio_path=None):
    source = (report.audio_recording_path if report else None) or audio_path
    try:
        recording = copy_recording(call, source)
    except OSError:
        log.exception("Could not copy the OGG to %s", call.out)
        recording = None

    t0 = call.placed_at
    duration = 0
    if report is not None:
        history = report.chat_history
        t0 = report.audio_recording_started_at or report.started_at or t0
        duration = report.duration

    rows = rows_from_history(history.items, t0, call.barge_ins) if history is not None else []
    duration = duration or (rows[-1]["t"] if rows else 0)
    ending = call.ended_by or "unknown"
    if not recording:
        log.warning("No recording for %s yet. Retrying at shutdown.", Path(call.out).name)
    _finish(call, ending, rows, render(call, rows, duration, ending, recording))
