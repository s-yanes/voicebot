import os

from livekit.agents import inference
from livekit.plugins import deepgram


def stt(keyterms=()):
    return deepgram.STTv2(
        model="flux-general-en",
        eot_threshold=0.7,
        eager_eot_threshold=0.5,
        eot_timeout_ms=3000,
        keyterm=list(keyterms),
    )


def llm(name=None, fast=True):
    name = name or os.getenv("LLM_MODEL", "openai/gpt-4.1-mini")
    if name.startswith("claude"):
        from livekit.plugins import anthropic

        return anthropic.LLM(model=name, effort="low") if fast else anthropic.LLM(model=name, max_tokens=8000)
    return inference.LLM(name)


def tts(speed=None):
    voice = os.getenv("TTS_VOICE", "flux-sienna-en")
    if voice.startswith("flux-"):
        return deepgram.TTSv2(model=voice, speed=speed)

    return deepgram.TTS(model=voice)
