"""Voice pipeline (Pipecat): browser mic -> VAD -> Sarvam STT -> turn detection -> Agent -> Sarvam TTS -> speaker.

The Agent is the exact same object the text console and the test harness use; this module only
adapts frames to it:
  * collects final transcripts for the current user turn
  * on end-of-turn runs agent.respond() and speaks each segment as soon as it exists
  * cancels the in-flight response on barge-in (InterruptionFrame)
  * switches the TTS voice language when the language policy switches
"""
from __future__ import annotations

import asyncio
import time

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    TTSUpdateSettingsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.sarvam.stt import SarvamSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from gtagent import config
from gtagent.agent.core import Agent
from gtagent.agent.langdetect import LANG_CODES

# bulbul:v4-flash: Sarvam's low-latency TTS, ₹2/1K chars (v3 is ₹3). Voices are per-language; the
# "shubh" talent covers Hindi + English, so the common Hindi<->English switch keeps one voice.
# Malayalam/Odia have no native voice yet -> Hindi voice still synthesises them (tested).
TTS_MODEL = "bulbul:v4-flash"
VOICES = {
    "hi-IN": "shubh_hi_customer", "en-IN": "shubh_en_narration_gentle", "mr-IN": "nilesh_mr_conversation",
    "bn-IN": "arnab_bn_conversation", "gu-IN": "bhavik_gu_conversation", "pa-IN": "anand_pa_conversation",
    "ta-IN": "vijay_ta_narration", "te-IN": "tarun_te_narration", "kn-IN": "chetan_kn_conversation",
}
DEFAULT_VOICE = VOICES["hi-IN"]
# Assamese TTS is beta-gated on Sarvam (400 without access) -> closest script/voice.
TTS_FALLBACK = {"as-IN": "bn-IN"}
KEYTERMS = ["Parachute", "Saffola", "Saffola Gold", "Saffola Active", "Saffola Oats", "Masala Oats", "Nihar",
            "Livon", "Set Wet", "Marico", "Advansed", "Jasmine", "Aloe Vera", "Peanut Butter", "Hair Cream"]


def tts_settings(lang_name: str, **extra) -> SarvamTTSService.Settings:
    code = LANG_CODES.get(lang_name, "en-IN")
    code = TTS_FALLBACK.get(code, code)
    return SarvamTTSService.Settings(language=Language(code), voice=VOICES.get(code, DEFAULT_VOICE), **extra)


class AgentProcessor(FrameProcessor):
    def __init__(self, agent: Agent, **kwargs):
        super().__init__(**kwargs)
        self.agent = agent
        self._buffer: list[str] = []
        self._stt_lang: str | None = None
        self._task: asyncio.Task | None = None
        self._tts_lang = agent.lang.current
        self._t_user_stop: float | None = None
        self._bot_speaking = False

    async def speak_opening(self):
        await self.push_frame(TTSSpeakFrame(self.agent.opening()))

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            if frame.text.strip():
                self._buffer.append(frame.text.strip())
                if frame.language:
                    self._stt_lang = str(frame.language.value if hasattr(frame.language, "value") else frame.language)
                self.agent.s.emit("stt_partial", text=frame.text, lang=self._stt_lang)
            return  # consumed; the agent decides what is spoken
        if isinstance(frame, UserStartedSpeakingFrame):
            self.agent.s.emit("user_speaking", state=True)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self.agent.s.emit("user_speaking", state=False)
            self._t_user_stop = time.perf_counter()
            await self._start_response()
        elif isinstance(frame, InterruptionFrame):
            if self._task and not self._task.done():
                self._task.cancel()
                self.agent.s.emit("barge_in")
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            if self._t_user_stop is not None:
                lat = time.perf_counter() - self._t_user_stop
                self.agent.s.emit("voice_latency", seconds=round(lat, 3))
                self._t_user_stop = None
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            if self.agent.s.ended:
                await asyncio.sleep(0.4)
                await self.push_frame(EndFrame())
        await self.push_frame(frame, direction)

    async def _start_response(self):
        text = " ".join(self._buffer).strip()
        self._buffer.clear()
        if not text:
            return
        if self._task and not self._task.done():
            self._task.cancel()
        self._task = asyncio.create_task(self._respond(text))

    async def _respond(self, text: str):
        try:
            async for seg in self.agent.respond(text, stt_lang=self._stt_lang, stt_prob=0.9 if self._stt_lang else None):
                if self.agent.lang.current != self._tts_lang:
                    self._tts_lang = self.agent.lang.current
                    await self.push_frame(TTSUpdateSettingsFrame(delta=tts_settings(self._tts_lang)))  # delta=, not settings= (dict only)
                await self.push_frame(TTSSpeakFrame(seg))
        except asyncio.CancelledError:
            pass
        except Exception as e:  # never kill the call on an agent error
            logger.exception(e)
            self.agent.s.emit("error", message=str(e))


async def run_voice_call(webrtc_connection, agent: Agent, on_done=None):
    lang0 = agent.lang.current
    transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    )
    stt = SarvamSTTService(
        api_key=config.SARVAM_API_KEY, mode="codemix", keyterms=KEYTERMS,
        settings=SarvamSTTService.Settings(model="saaras:v4"),
    )
    tts = SarvamTTSService(
        api_key=config.SARVAM_API_KEY,
        settings=tts_settings(lang0, model=TTS_MODEL, pace=1.05),
    )
    vad = VADProcessor(vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.4)))
    turns = UserTurnProcessor(user_turn_strategies=UserTurnStrategies(
        stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.5)]))
    brain = AgentProcessor(agent)

    pipeline = Pipeline([transport.input(), vad, stt, turns, brain, tts, transport.output()])
    task = PipelineTask(pipeline, params=PipelineParams(enable_metrics=True), idle_timeout_secs=120)

    @transport.event_handler("on_client_connected")
    async def _connected(_t, _c):
        agent.s.emit("call_connected", mode="voice")
        await brain.speak_opening()

    @transport.event_handler("on_client_disconnected")
    async def _disconnected(_t, _c):
        await task.cancel()

    runner = PipelineRunner(handle_sigint=False)
    try:
        await runner.run(task)
    finally:
        log = agent.finalize()
        if on_done:
            on_done(log)
