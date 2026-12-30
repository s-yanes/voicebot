"""LiveKit worker for outbound patient calls."""

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from livekit import api
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    ToolResult,
    cli,
    function_tool,
    room_io,
)
from livekit.agents.beta.tools import EndCallTool, send_dtmf_events

import models
import prompts
from transcripts import ENDINGS, WHO, copy_recording, mark_started, write_call_files, write_failed_call

load_dotenv(Path(__file__).with_name(".env"))
log = logging.getLogger("patient")

def test_line():
    number = os.getenv("TEST_LINE", "").strip()
    if not re.fullmatch(r"\+[1-9][0-9]{7,14}", number):
        raise ValueError("Set TEST_LINE to an authorized test number in E.164 format.")
    return number


AGENT_NAME = "patient-caller"
CLINIC = "clinic-agent"

MAX_CALL_SECONDS = int(os.getenv("MAX_CALL_SECONDS", "240"))
SILENCE_BEFORE_NUDGE = 8.0
MAX_NUDGES = 3
BARGE_AFTER_WORDS = 14
MAX_BARGE_INS = 3
BARGE_COOLDOWN = 20.0

_background = set()


@dataclass
class CallInfo:
    scenario: str
    title: str
    persona: str
    out: str
    placed_at: float = field(default_factory=time.time)
    answered_at: float = 0.0
    barge_ins: list[float] = field(default_factory=list)
    ended_by: str = ""
    error: str = ""


class Patient(Agent):
    def __init__(self, instructions):
        super().__init__(
            instructions=instructions,
            tools=[
                EndCallTool(
                    extra_description=(
                        "You are the caller here. Use this once you've got through what you called about, "
                        "when the clinic's agent has said goodbye, or when you're getting nowhere."
                    ),
                    end_instructions="Say a short, natural goodbye in character. One sentence.",
                ),
                send_dtmf_events,
            ],
        )

    @function_tool
    async def keep_listening(self, ctx: RunContext):
        """Stay silent and keep listening instead of replying. Use this when the clinic's agent asked
        you to hold, said it is looking something up, or stopped in the middle of a sentence."""
        return ToolResult("You stayed quiet.", reply_required=False)


async def dial(ctx: JobContext):
    request = api.CreateSIPParticipantRequest(
        room_name=ctx.room.name,
        sip_call_to=test_line(),
        sip_number=os.environ["SIP_FROM_NUMBER"],
        participant_identity=CLINIC,
        participant_name="Clinic phone agent",
        wait_until_answered=True,
    )
    if os.getenv("SIP_OUTBOUND_TRUNK_ID"):
        request.sip_trunk_id = os.environ["SIP_OUTBOUND_TRUNK_ID"]
    else:
        request.trunk.CopyFrom(
            api.SIPOutboundConfig(
                hostname=os.environ["SIP_TRUNK_HOST"],
                auth_username=os.environ["SIP_USERNAME"],
                auth_password=os.environ["SIP_PASSWORD"],
            )
        )
    # Bound the phone leg even if the worker exits.
    request.max_call_duration.FromSeconds(MAX_CALL_SECONDS + 45)
    request.ringing_timeout.FromSeconds(40)

    log.info("Dialing test line")
    await ctx.api.sip.create_sip_participant(request)


def wire_up(session, call, persona, hang_up):
    # Ringing time should never trigger a silence prompt.
    quiet_since = time.time()
    nudges = 0

    @session.on("user_state_changed")
    def on_user_state(ev):
        nonlocal quiet_since, nudges
        quiet_since = time.time()
        if ev.new_state == "speaking":
            nudges = 0

    @session.on("agent_state_changed")
    def on_agent_state(ev):
        nonlocal quiet_since
        quiet_since = time.time()

    @session.on("close")
    def on_close(ev):
        if not call.ended_by:
            call.ended_by = ENDINGS.get(ev.reason.value, ev.reason.value)
        if ev.error and not call.error:
            call.error = f"Voice session failed: {type(ev.error).__name__}"
            log.error("%s", call.error)

    async def watch_for_dead_air():
        nonlocal quiet_since, nudges
        while True:
            await asyncio.sleep(0.5)
            someone_busy = session.user_state == "speaking" or session.agent_state in ("speaking", "thinking")
            if someone_busy or not call.answered_at:
                quiet_since = time.time()
            elif time.time() - quiet_since > SILENCE_BEFORE_NUDGE:
                if nudges == MAX_NUDGES:
                    await hang_up("gave up after repeated silence")
                    return
                nudges += 1
                quiet_since = time.time()
                session.generate_reply(instructions=prompts.SILENCE_NOTE)

    watchdog = asyncio.create_task(watch_for_dead_air())
    _background.add(watchdog)
    watchdog.add_done_callback(_background.discard)
    session.on("close", lambda _: watchdog.cancel())

    last_barge = 0.0
    patient_turns = 0

    @session.on("user_input_transcribed")
    def on_heard(ev):
        nonlocal last_barge
        if ev.is_final or not persona.barges_in:
            return
        ready = (
            len(ev.transcript.split()) >= BARGE_AFTER_WORDS
            and len(call.barge_ins) < MAX_BARGE_INS
            and time.time() - last_barge > BARGE_COOLDOWN
            and patient_turns >= 1
            and session.agent_state == "listening"
        )
        if ready:
            last_barge = time.time()
            call.barge_ins.append(last_barge)
            session.generate_reply(instructions=prompts.barge_in_note(ev.transcript), allow_interruptions=False)

    @session.on("conversation_item_added")
    def on_item(ev):
        nonlocal patient_turns
        item = ev.item
        if getattr(item, "type", "") != "message" or item.role not in WHO or not item.text_content:
            return
        if item.role == "assistant":
            patient_turns += 1
        log.info("%s %s", WHO[item.role], item.text_content)


server = AgentServer()


async def save_call(ctx: JobContext):
    try:
        session = ctx.primary_session
    except RuntimeError:
        return
    call = session.userdata
    if call.error and not call.answered_at:
        return
    try:
        report = ctx.make_session_report()
    except Exception:
        log.exception("Could not build the LiveKit report. Saving from session history.")
        report = None
    write_call_files(call, report, history=session.history, audio_path=ctx.session_directory / "audio.ogg")


@server.rtc_session(agent_name=AGENT_NAME, on_session_end=save_call)
async def call_clinic(ctx: JobContext):
    job = json.loads(ctx.job.metadata or "{}")
    extras, keyterms, scenarios = prompts.load_playbook()
    scenario = scenarios[job.get("scenario") or os.getenv("SCENARIO", "schedule_new")]
    persona = prompts.PERSONAS[job.get("persona") or os.getenv("PERSONA", "control")]
    name = job.get("name") or f"manual-{time.strftime('%H%M%S')}-{scenario.id}-{persona.name}"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid call name")
    call = CallInfo(
        scenario=scenario.id,
        title=scenario.title,
        persona=persona.name,
        out=str(Path(__file__).resolve().parent / "calls" / name),
    )
    log.info("%s (%s)", scenario.id, persona.name)
    mark_started(call)

    async def finish_job(reason):
        # Keep the worker alive until LiveKit has finished with the recording.
        try:
            if call.answered_at:
                audio = ctx.session_directory / "audio.ogg"
                if not Path(call.out + ".json").is_file():
                    call.error = call.error or f"Session ended before saving the report ({reason})"
                    write_call_files(call, None, history=ctx.primary_session.history, audio_path=audio)
                elif not Path(call.out + ".ogg").is_file():
                    copy_recording(call, audio)
            elif not Path(call.out + ".json").is_file():
                call.error = call.error or f"Session ended before the clinic answered ({reason})"
                write_failed_call(call)
        finally:
            Path(call.out + ".inprogress").unlink(missing_ok=True)

    ctx.add_shutdown_callback(finish_job)

    async def hang_up(why):
        call.ended_by = why
        await ctx.delete_room()

    stage = "starting the voice session"
    try:
        session = AgentSession(
            stt=models.stt(keyterms),
            llm=models.llm(),
            tts=models.tts(speed=persona.speed),
            turn_handling={
                "turn_detection": "stt",
                "endpointing": {"min_delay": persona.reply_delay, "max_delay": 3.0},
                "interruption": persona.interruption,
            },
            user_away_timeout=None,
            userdata=call,
        )
        patient = Patient(prompts.build_instructions(scenario, persona, extras))
        wire_up(session, call, persona, hang_up)
        await ctx.connect()

        # Capture the greeting from the first word.
        await session.start(
            agent=patient,
            room=ctx.room,
            room_options=room_io.RoomOptions(participant_identity=CLINIC, delete_room_on_close=True),
            record=True,
        )
        if not ctx.is_fake_job():
            stage = "waiting for the clinic to answer"
            await dial(ctx)
        call.answered_at = time.time()
        log.info("connected")
    except Exception as e:
        why = (
            f"SIP {e.sip_status_code} {e.sip_status}"
            if isinstance(e, api.SipCallError)
            else f"{type(e).__name__}: {e}"
        )
        call.error = f"Failed while {stage} ({why})"
        log.exception("%s", call.error)
        try:
            write_failed_call(call)
            if not ctx.is_fake_job() and ctx.room.isconnected():
                await ctx.delete_room()
        finally:
            ctx.shutdown(reason="call setup failed")
        return

    async def time_limit():
        await asyncio.sleep(MAX_CALL_SECONDS)
        try:
            goodbye = session.generate_reply(instructions=prompts.TIME_UP_NOTE, allow_interruptions=False)
            await asyncio.wait_for(goodbye, timeout=15)
        except Exception:
            log.debug("The goodbye did not finish before hangup", exc_info=True)
        await hang_up("hit the time limit")

    clock = asyncio.create_task(time_limit())
    _background.add(clock)
    clock.add_done_callback(_background.discard)
    session.on("close", lambda _: clock.cancel())


def warm_up_audio():
    # Initialize the shared FFT cache before any audio threads race for it.
    # https://github.com/livekit/rust-sdks/issues/1614
    from livekit import rtc

    rates = [(24000, 16000), (24000, 48000), (16000, 24000),
             (48000, 16000), (22050, 24000), (44100, 24000)]
    for source, target in rates:
        silence = rtc.AudioFrame.create(source, 1, source // 10)
        for quality in rtc.AudioResamplerQuality:
            resampler = rtc.AudioResampler(source, target, quality=quality)
            for _ in range(5):
                resampler.push(silence)
            resampler.flush()


if __name__ == "__main__":
    if os.name == "nt":
        warm_up_audio()
        print("Windows audio warm-up complete.", flush=True)
    cli.run_app(server)
