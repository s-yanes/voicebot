"""Dispatch one call at a time and wait for its recording and transcript."""

import argparse
import asyncio
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from livekit import api

import prompts
from agent import AGENT_NAME, MAX_CALL_SECONDS, test_line

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
CALLS = HERE / "calls"
PAUSE_BETWEEN_CALLS = 6


def check_env():
    problems = []
    try:
        test_line()
    except ValueError as exc:
        problems.append(str(exc))
    for var in [
        "LIVEKIT_URL",
        "LIVEKIT_API_KEY",
        "LIVEKIT_API_SECRET",
        "DEEPGRAM_API_KEY",
        "SIP_FROM_NUMBER",
        "PATIENT_NAME",
        "PATIENT_DOB",
    ]:
        if not os.getenv(var):
            problems.append(f"{var} is not set")

    has_trunk_id = bool(os.getenv("SIP_OUTBOUND_TRUNK_ID"))
    has_inline = all(os.getenv(v) for v in ["SIP_TRUNK_HOST", "SIP_USERNAME", "SIP_PASSWORD"])
    if not (has_trunk_id or has_inline):
        problems.append("set SIP_OUTBOUND_TRUNK_ID, or all of SIP_TRUNK_HOST / SIP_USERNAME / SIP_PASSWORD")

    caller = os.getenv("SIP_FROM_NUMBER", "")
    if caller and not re.fullmatch(r"\+[1-9]\d{7,14}", caller):
        problems.append("SIP_FROM_NUMBER must be in E.164 format")
    if os.getenv("LLM_MODEL", "").startswith("claude") and not os.getenv("ANTHROPIC_API_KEY"):
        problems.append("LLM_MODEL is a Claude model but ANTHROPIC_API_KEY is not set")

    if problems:
        sys.exit("Can't start, fix .env first:\n  - " + "\n  - ".join(problems))


def start_worker():
    worker = subprocess.Popen(
        [sys.executable, "agent.py", "dev", "--no-reload", "--log-level", "info"],
        cwd=HERE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"},
        # Let the runner handle Ctrl+C and give the worker time to save the call.
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
    )
    ready = threading.Event()
    registered = False

    def pump():
        nonlocal registered
        for line in worker.stdout:
            print("  | " + line, end="", flush=True)
            if "registered worker" in line:
                registered = True
                ready.set()
        ready.set()

    threading.Thread(target=pump, daemon=True).start()
    if not ready.wait(timeout=90):
        worker.terminate()
        sys.exit("The worker didn't register with LiveKit within 90s. Check the LIVEKIT_* values in .env.")
    if not registered or worker.poll() is not None:
        sys.exit("The voice worker stopped during startup. Check the error above.")
    return worker


def next_call_number():
    taken = [int(m.group(1)) for f in CALLS.glob("*") if (m := re.match(r"(\d+)-", f.name))]
    return max(taken, default=0) + 1


async def drop_room(lk, room):
    try:
        await lk.room.delete_room(api.DeleteRoomRequest(room=room))
    except Exception:
        log.debug("Could not close %s. It may already be gone.", room, exc_info=True)


async def stop_and_save(lk, room, marker):
    await drop_room(lk, room)
    # Windows can kill the worker before its save callback runs.
    for _ in range(60):
        if not marker.exists():
            return
        await asyncio.sleep(0.5)
    print("The worker did not finish saving. Keeping the marker and any partial files.")


def check_result(out):
    try:
        saved = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"  Cannot read the call result: {exc}")
        return None
    if error := saved["call"].get("error"):
        print(f"  FAILED: {error}")
        return None

    audio, transcript = out.with_suffix(".ogg"), out.with_suffix(".txt")
    if not transcript.is_file() or not transcript.stat().st_size:
        print(f"  Missing transcript: {transcript}")
        return None
    try:
        with audio.open("rb") as stream:
            header = stream.read(64)
        if not header.startswith(b"OggS") or b"OpusHead" not in header:
            print(f"  Missing or invalid OGG audio: {audio}")
            return None
    except OSError as exc:
        print(f"  Cannot read the recording: {exc}")
        return None

    turns = [t for t in saved["turns"] if not t.get("tool") and t.get("text", "").strip()]
    if not {"AGENT", "PATIENT"}.issubset({t["who"] for t in turns}):
        print("  Missing one side of the conversation. Check the recording before continuing.")
        return None
    print(f"  {audio.name} ({len(turns)} turns, {saved['ending']})")
    return len(turns) >= 4


async def place_call(lk, scenario, persona, number, worker=None):
    name = f"{number:02d}-{scenario}-{persona}"
    out = CALLS / name
    room = f"call-{name}-{secrets.token_hex(3)}"
    print(f"\nCall {number:02d} | {scenario} | {persona}")

    result, marker = Path(f"{out}.json"), Path(f"{out}.inprogress")
    placed = time.monotonic()
    try:
        await lk.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(
                agent_name=AGENT_NAME,
                room=room,
                metadata=json.dumps({"scenario": scenario, "persona": persona, "name": name}),
            )
        )
        while not result.exists() or marker.exists():
            waited = time.monotonic() - placed
            if worker is not None and worker.poll() is not None:
                await drop_room(lk, room)
                print(f"  Worker exited early (code {worker.returncode}). Check its last messages.")
                return None
            if waited > 45 and not marker.exists() and not result.exists():
                await drop_room(lk, room)
                sys.exit(
                    "The worker never picked this call up. Is agent.py running and registered as "
                    f"'{AGENT_NAME}' on the same LiveKit project?"
                )
            if waited > MAX_CALL_SECONDS + 150:
                print("  call never finished, hanging up")
                await stop_and_save(lk, room, marker)
                return None
            await asyncio.sleep(1)
    except (asyncio.CancelledError, KeyboardInterrupt):
        await stop_and_save(lk, room, marker)
        raise

    return check_result(out)


async def main():
    _, _, scenarios = prompts.load_playbook()
    parser = argparse.ArgumentParser(description="Call the configured test line once per scenario.")
    parser.add_argument("scenarios", nargs="*", help="scenario ids (default: all of them)")
    parser.add_argument("--persona", choices=["control", "angry", "both"], default="control")
    parser.add_argument("--list", action="store_true", help="show the scenarios and exit")
    parser.add_argument(
        "--no-worker", action="store_true", help="don't start agent.py (you're running it yourself)"
    )
    args = parser.parse_args()

    if args.list:
        for s in scenarios.values():
            print(f"{s.id:26} {s.title}")
        return

    unknown = [s for s in args.scenarios if s not in scenarios]
    if unknown:
        sys.exit(f"No such scenario: {', '.join(unknown)}. Try --list.")
    personas = ["control", "angry"] if args.persona == "both" else [args.persona]
    plan = [(s, p) for s in (args.scenarios or list(scenarios)) for p in personas]

    check_env()
    CALLS.mkdir(exist_ok=True)
    print(f"{len(plan)} call(s), up to {MAX_CALL_SECONDS} seconds each.")

    worker = None if args.no_worker else start_worker()
    lk = api.LiveKitAPI()
    saved_count = 0
    try:
        for index, (scenario, persona) in enumerate(plan):
            if index:
                await asyncio.sleep(PAUSE_BETWEEN_CALLS)
            ok = await place_call(lk, scenario, persona, next_call_number(), worker)
            if ok is None:
                print("Run stopped.")
                break
            saved_count += ok
    finally:
        await lk.aclose()
        if worker and worker.poll() is None:
            worker.terminate()

    print(f"\n{saved_count}/{len(plan)} calls saved with audio and at least four turns across both speakers.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nstopped")
