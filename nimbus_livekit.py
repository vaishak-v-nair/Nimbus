"""Nimbus on LiveKit Agents - same brain, LiveKit's ears for WHEN you stopped talking.

WHAT THIS ADDS over nimbus_live.py:

  SEMANTIC TURN-TAKING   LiveKit's multilingual end-of-turn model reads the words, not
                         just the silence, so "remind me to call... um... the bank"
                         is not cut off at the pause. Includes Hindi.
  REACH                  the same agent joins a LiveKit room, so you can talk to your
                         Nimbus from your phone or any browser - self-host the open-
                         source livekit-server, or LiveKit Cloud's free build tier.

WHAT STAYS NIMBUS: the ears are local faster-whisper, the mouth is local Kokoro, and
every turn goes through nimbus.agent.Agent - the router, the tools, the spoken-confirm
safety gate and the audit log. LiveKit is transport and turn-taking, never the brain.

LICENCE NOTE, read before changing this file: the end-of-turn model is under the
LiveKit Model License, which allows it ONLY inside LiveKit Agents - "not on a
standalone basis". That is why it lives here, in a LiveKit agent, and was not lifted
into nimbus/listen.py. Do not move it.

Run:
  uv run nimbus_livekit.py download-files     once: fetch VAD + turn-detector weights
  uv run nimbus_livekit.py console            talk to it here, no server, no account
  uv run nimbus_livekit.py dev                join rooms (needs LIVEKIT_URL, _API_KEY,
                                              _API_SECRET in .env) - phone / browser
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
load_dotenv(ROOT / ".env", override=True)

from livekit.agents import (  # noqa: E402
    DEFAULT_API_CONNECT_OPTIONS, Agent, AgentSession, APIConnectOptions, JobContext,
    JobProcess, cli, stt, tts, utils,
)
from livekit.agents import WorkerOptions  # noqa: E402
from livekit.plugins import silero  # noqa: E402
from livekit.plugins.turn_detector.multilingual import MultilingualModel  # noqa: E402

log = logging.getLogger("nimbus.livekit")
LANG = os.environ.get("NIMBUS_LANG", "en").lower()


# ------------------------------------------------------------------- ears (local)

class WhisperSTT(stt.STT):
    """faster-whisper, on this machine. Speech is Class L: it never leaves.

    Non-streaming: LiveKit's VAD cuts the utterance, the turn detector decides it is
    finished, and the whole buffer is transcribed once - the same shape as
    nimbus_live.py, with the same anti-hallucination thresholds (smoke_test.transcribe).
    """

    def __init__(self) -> None:
        super().__init__(capabilities=stt.STTCapabilities(streaming=False,
                                                          interim_results=False))

    async def _recognize_impl(self, buffer, *, language=None,
                              conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS):
        import smoke_test as st

        frame = utils.merge_frames(buffer)
        pcm = np.frombuffer(frame.data, dtype=np.int16).astype(np.float32) / 32768.0
        if frame.num_channels > 1:
            pcm = pcm.reshape(-1, frame.num_channels).mean(axis=1)
        if frame.sample_rate != 16000:
            idx = np.linspace(0, len(pcm) - 1, int(len(pcm) * 16000 / frame.sample_rate))
            pcm = np.interp(idx, np.arange(len(pcm)), pcm).astype(np.float32)
        st.QUIET = True
        text = await asyncio.to_thread(st.transcribe, pcm)
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language=LANG if LANG != "auto" else "en",
                                         text=text or "")])


# ------------------------------------------------------------------ mouth (local)

class KokoroTTS(tts.TTS):
    """The persona's own voice (Kokoro / Piper / fx / blend), rendered locally."""

    def __init__(self, voice: str) -> None:
        import smoke_test as st

        self._render, sr = st._load_voice(voice)
        super().__init__(capabilities=tts.TTSCapabilities(streaming=False),
                         sample_rate=sr, num_channels=1)

    def synthesize(self, text: str, *,
                   conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS):
        return _KokoroStream(tts=self, input_text=text, conn_options=conn_options)


class _KokoroStream(tts.ChunkedStream):
    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        audio = await asyncio.to_thread(self._tts._render, self._input_text)
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes()
        output_emitter.initialize(request_id=utils.shortuuid(),
                                  sample_rate=self._tts.sample_rate, num_channels=1,
                                  mime_type="audio/pcm")
        output_emitter.push(pcm)
        output_emitter.flush()


# ------------------------------------------------------------------ brain (Nimbus)

class Nimbus(Agent):
    """Every user turn goes to nimbus.agent.Agent.turn - routing, tools, the confirm
    gate. LiveKit's own LLM layer is bypassed entirely by overriding llm_node."""

    def __init__(self) -> None:
        from nimbus.agent import Agent as Brain, load_persona

        prompt, self.voice = load_persona()
        from nimbus import skills_bridge

        skills_bridge.load()
        self.brain = Brain(system=prompt)
        super().__init__(instructions="(Nimbus routes its own prompts)")

    async def llm_node(self, chat_ctx, tools, model_settings):
        said = ""
        for item in reversed(chat_ctx.items):
            if getattr(item, "role", None) == "user":
                said = item.text_content or ""
                break
        if not said.strip():
            return None
        result = await asyncio.to_thread(self.brain.turn, said)
        return result.text


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext) -> None:
    nimbus = Nimbus()
    session = AgentSession(
        vad=ctx.proc.userdata["vad"],
        stt=WhisperSTT(),
        tts=KokoroTTS(nimbus.voice),
        turn_detection=MultilingualModel(),
    )
    await session.start(agent=nimbus, room=ctx.room)
    await session.say("Nimbus here.")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
