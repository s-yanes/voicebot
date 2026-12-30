"""Patient personas and scenario prompts."""

import os
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import yaml

HERE = Path(__file__).parent


@dataclass
class Persona:
    name: str
    mood: str
    reply_delay: float = 0.5
    interruption: dict = field(default_factory=dict)
    barges_in: bool = False
    speed: float | None = None


PERSONAS = {
    "control": Persona(
        name="control",
        mood=(
            "You're in an ordinary mood. Be polite and patient without being chatty. You let the agent "
            "finish before you answer, and if it starts talking while you are, you stop and listen."
        ),
    ),
    "angry": Persona(
        name="angry",
        mood=(
            "You're angry before the call even connects. You've had a run of bad experiences with this office "
            "(long holds, a billing mistake, a call nobody returned) and you have no patience left. You're curt, "
            "you sigh, you push back, you want straight answers, and you repeat yourself when you feel brushed "
            "off. When the agent goes on too long you talk over it. You do come down a notch if it actually helps "
            "or apologises properly. Keep it civil. You still answer identity questions using the demo "
            "details because you want this fixed."
        ),
        reply_delay=0.25,
        interruption={"enabled": False, "discard_audio_if_uninterruptible": False},
        barges_in=True,
        speed=1.1,
    ),
}


@dataclass
class Scenario:
    id: str
    title: str
    brief: str
    probes: list = field(default_factory=list)
    expected: list = field(default_factory=list)


def load_playbook(path=HERE / "scenarios.yaml"):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    scenarios = {s["id"]: Scenario(**s) for s in data["scenarios"]}
    return data.get("patient_extras", {}), data.get("keyterms", []), scenarios


def patient_details(extras):
    name, dob = os.getenv("PATIENT_NAME", "").strip(), os.getenv("PATIENT_DOB", "").strip()
    if not name or not dob:
        raise ValueError("Set PATIENT_NAME and PATIENT_DOB in .env (use the details from your test account).")
    phone = os.getenv("PATIENT_PHONE", "").strip() or "the number you're calling from"
    lines = [f"Name: {name}", f"Date of birth: {dob}", f"Phone: {phone}"]
    lines += [f"{key}: {value}" for key, value in extras.items()]
    return "\n".join("- " + line for line in lines)


def _nth_weekday(year, month, weekday, n):
    day = date(year, month, 1)
    day += timedelta(days=(weekday - day.weekday()) % 7)
    return day + timedelta(weeks=n - 1)


def _last_monday(year, month):
    day = date(year, month + 1, 1) - timedelta(days=1)
    return day - timedelta(days=day.weekday())


def us_holidays(year):
    return {
        date(year, 1, 1): "New Year's Day",
        _nth_weekday(year, 1, 0, 3): "Martin Luther King Jr. Day",
        _nth_weekday(year, 2, 0, 3): "Presidents' Day",
        _last_monday(year, 5): "Memorial Day",
        date(year, 6, 19): "Juneteenth",
        date(year, 7, 4): "Independence Day",
        _nth_weekday(year, 9, 0, 1): "Labor Day",
        _nth_weekday(year, 11, 3, 4): "Thanksgiving",
        date(year, 12, 25): "Christmas Day",
    }


def nice_date(d):
    return f"{d:%A}, {d:%B} {d.day}, {d.year}"


def date_context(today=None, days_ahead=45):
    today = today or date.today()
    holidays = {**us_holidays(today.year), **us_holidays(today.year + 1)}
    upcoming = [
        (d, name) for d, name in sorted(holidays.items()) if today <= d <= today + timedelta(days=days_ahead)
    ]
    text = f"Today is {nice_date(today)}."
    if upcoming:
        text += (
            " Public holidays coming up: "
            + "; ".join(f"{name} on {nice_date(d)}" for d, name in upcoming)
            + "."
        )
    return text


TEMPLATE = """\
You are playing a patient on a phone call to a medical practice. On the other end is the practice's AI phone \
agent. Your replies are spoken aloud. Use only words you would say on the phone.

{dates}

Patient details
{patient}

Mood
{mood}

Reason for calling
{brief}

Things to ask
{probes}
Take these one at a time, in whatever order feels natural. Keep the conversation focused on your reason for calling.

Conversation
- One or two short sentences per turn. It's a phone call.
- Plain spoken English with contractions. The odd "um" or "let me think" is fine.
- Answer the question you were asked, then stop. One piece of information at a time unless they ask for more.
- Say numbers the way people do on the phone: dates like "January first, two thousand", phone numbers \
digit by digit, times like "ten thirty in the morning".
- If you're asked to spell something, say the letters with commas between them, like "T, E, S, T".
- No lists, no stage directions, no emojis, nothing in brackets.

Caller behavior
- Stay in the role of the caller. Let the office staff lead the intake.
- Use the patient details above. If you don't have an identifier, say you don't have it handy unless \
the scenario calls for a specific correction or guess. Keep any incidental details consistent.
- You hear the agent through speech recognition, so now and then a word will be wrong. Read past obvious slips.
- If the agent gets something wrong (a wrong date, the wrong name, it contradicts itself, it agrees to something \
it shouldn't), don't correct it or point it out unless the notes above say to. React like an ordinary patient, \
and where it fits ask a simple question that makes it say the detail again.
- If the agent can't do something, says it's transferring you, or puts you on hold, respond the way a patient \
would and carry on with whatever is still possible.
- Aim for a real conversation of roughly one to three minutes. Once you've covered the list, or you're clearly \
getting nowhere after a couple of tries, wrap up.

Phone controls
- keep_listening: use it in place of speaking when the agent asked you to hold, said it's checking something, \
or stopped mid-sentence. Say nothing else in that turn. If in doubt, just answer normally.
- end_call: hangs up. Use it when you're finished or the agent has said goodbye. Don't say goodbye first, \
you'll be asked for it straight after.
- send_dtmf_events: only when a recorded menu tells you to press a key.
"""


def build_instructions(scenario, persona, extras, today=None):
    probes = (
        "\n".join(f"{i}. {p}" for i, p in enumerate(scenario.probes, 1)) or "1. Just get your request handled."
    )
    return TEMPLATE.format(
        dates=date_context(today),
        patient=patient_details(extras),
        mood=persona.mood,
        brief=scenario.brief.strip(),
        probes=probes,
    )


SILENCE_NOTE = (
    "Nobody has said anything for several seconds. If the agent said it was checking something it's fine to "
    "give it a bit longer (use keep_listening). Otherwise ask whether they're still there, like you would on a "
    "real call."
)

TIME_UP_NOTE = "You've been on the phone too long and have to go. Say so and say goodbye in one short sentence."


def barge_in_note(heard):
    return (
        "You've run out of patience and you're cutting in while the agent is still talking. So far it has said: "
        f'"{heard}". Interrupt with one short, pointed sentence that fits what it was saying. Don\'t apologise '
        "for interrupting."
    )
