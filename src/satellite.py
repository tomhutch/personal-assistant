import asyncio
import concurrent.futures
import logging
import threading
import uuid

import numpy as np
from aioesphomeapi import APIClient, VoiceAssistantEventType, VoiceAssistantTimerEventType
from openwakeword.vad import VAD

from command_handler import handle_voice_command
from config import (
    COMMAND_MAX_DURATION,
    COMMAND_MIN_SPEECH_RMS,
    COMMAND_SILENCE_DURATION,
    COMMAND_VAD_THRESHOLD,
    MIC_INPUT_GAIN,
    SAMPLE_RATE,
)
from satellite_config import SatelliteConfig
from speech import synthesize
from turn_context import TurnContext

logger = logging.getLogger(__name__)
E = VoiceAssistantEventType
T = VoiceAssistantTimerEventType
MAX_AUDIO_BYTES = int(SAMPLE_RATE * COMMAND_MAX_DURATION) * 2
FRAME_SAMPLES = 1920
IDLE_TIMEOUT = 3.0
MAX_TURN_SECONDS = 40.0


class Utterance:
    def __init__(self, vad):
        self.vad = vad
        if vad:
            vad.reset_states()
        self.audio = bytearray()
        self.pending = bytearray()
        self.speech = False
        self.quiet_samples = 0

    def add(self, data: bytes) -> bool:
        if len(data) % 2:
            raise ValueError("Satellite sent an incomplete PCM sample")
        data = data[:MAX_AUDIO_BYTES - len(self.audio)]
        if MIC_INPUT_GAIN != 1.0:
            pcm = np.frombuffer(data, dtype="<i2").astype(np.float32)
            data = np.clip(pcm * MIC_INPUT_GAIN, -32768, 32767).astype("<i2").tobytes()
        self.audio.extend(data)
        self.pending.extend(data)
        while len(self.pending) >= FRAME_SAMPLES * 2:
            frame = bytes(self.pending[:FRAME_SAMPLES * 2])
            del self.pending[:FRAME_SAMPLES * 2]
            pcm = np.frombuffer(frame, dtype="<i2")
            if self.vad:
                active = self.vad.predict(pcm, frame_size=480) >= COMMAND_VAD_THRESHOLD
            else:
                normalized = pcm.astype(np.float32) / 32768.0
                active = np.sqrt(np.mean(normalized ** 2)) > COMMAND_MIN_SPEECH_RMS
            if active:
                self.speech = True
                self.quiet_samples = 0
            elif self.speech:
                self.quiet_samples += FRAME_SAMPLES
                if self.quiet_samples >= SAMPLE_RATE * COMMAND_SILENCE_DURATION:
                    return True
        return (
            len(self.audio) >= MAX_AUDIO_BYTES
            or (not self.speech and len(self.audio) >= SAMPLE_RATE * 2 * 3)
        )

    def samples(self):
        return np.frombuffer(bytes(self.audio), dtype="<i2").astype(np.float32) / 32768.0


class Satellite:
    def __init__(self, config: SatelliteConfig, slots: asyncio.Semaphore, executor):
        self.config = config
        self.slots = slots
        self.executor = executor
        self.client = None
        self.loop = asyncio.get_running_loop()
        self.disconnected = asyncio.Event()
        self.utterance = None
        self.cancel = None
        self.task = None
        self.vad = VAD() if COMMAND_VAD_THRESHOLD > 0 else None
        self.last_audio = 0.0

    def event(self, event_type, data=None):
        if self.client is None:
            raise ConnectionError("Satellite is disconnected")
        self.client.send_voice_assistant_event(event_type, data or {})

    async def start_turn(self, conversation_id, flags, settings, wake_word):
        if self.task is not None or self.slots.locked():
            logger.warning("Satellite %s is busy", self.config.satellite_id)
            return None
        await self.slots.acquire()
        self.cancel = threading.Event()
        try:
            self.utterance = Utterance(self.vad)
            self.utterance_done = asyncio.Event()
            self.last_audio = self.loop.time()
            self.event(E.VOICE_ASSISTANT_RUN_START)
            self.event(E.VOICE_ASSISTANT_STT_START)
            self.task = asyncio.create_task(self.watch_turn())
            logger.info("Satellite %s started a voice turn", self.config.satellite_id)
        except Exception:
            logger.exception("Could not start satellite %s turn", self.config.satellite_id)
            self.cancel.set()
            self.cancel = None
            self.utterance = None
            self.slots.release()
            return None
        return 0

    async def receive_audio(self, data):
        if self.utterance is None or self.utterance_done.is_set():
            return
        self.last_audio = self.loop.time()
        try:
            speech_started = self.utterance.speech
            done = self.utterance.add(data)
        except ValueError:
            logger.exception("Invalid audio from satellite %s", self.config.satellite_id)
            if self.cancel:
                self.cancel.set()
            self.event(E.VOICE_ASSISTANT_ERROR, {
                "code": "invalid-audio", "message": "The satellite sent invalid audio."
            })
            return
        if self.utterance.speech and not speech_started:
            logger.debug("Satellite %s detected speech", self.config.satellite_id)
            self.event(E.VOICE_ASSISTANT_STT_VAD_START)
        if done:
            if self.utterance.speech:
                self.event(E.VOICE_ASSISTANT_STT_VAD_END)
            self.utterance_done.set()

    async def stop_turn(self, abort):
        if abort:
            if self.cancel:
                self.cancel.set()
        elif self.utterance is not None:
            self.utterance_done.set()

    async def watch_turn(self):
        started = self.loop.time()
        ended = False
        try:
            while not self.utterance_done.is_set() and not self.cancel.is_set():
                if self.loop.time() - self.last_audio > IDLE_TIMEOUT:
                    raise TimeoutError("Satellite audio stalled")
                if self.loop.time() - started > COMMAND_MAX_DURATION + IDLE_TIMEOUT:
                    raise TimeoutError("Satellite recording timed out")
                await asyncio.sleep(0.1)
            if self.cancel.is_set():
                return
            if not self.utterance.speech:
                logger.warning("Satellite %s detected no speech", self.config.satellite_id)
                self.event(E.VOICE_ASSISTANT_ERROR, {
                    "code": "no-speech", "message": "No speech was detected."
                })
                return
            audio = self.utterance.samples()
            self.utterance = None
            logger.info(
                "Satellite %s processing %.1f seconds of audio",
                self.config.satellite_id, len(audio) / SAMPLE_RATE,
            )
            context = TurnContext(
                satellite_id=self.config.satellite_id,
                area=self.config.area,
                media_player_entity_id=self.config.media_player_entity_id,
                speak=self.speak,
                alarm=self.alarm,
                transcript=self.transcript,
            )
            future = self.loop.run_in_executor(
                self.executor,
                lambda: handle_voice_command(
                    None, 0.001, shutdown_event=self.cancel, audio_data=audio,
                    context=context,
                ),
            )
            try:
                await asyncio.wait_for(asyncio.shield(future), MAX_TURN_SECONDS)
            except asyncio.TimeoutError:
                self.cancel.set()
                logger.error("Satellite %s turn timed out", self.config.satellite_id)
                self.event(E.VOICE_ASSISTANT_ERROR, {
                    "code": "timeout", "message": "The assistant timed out."
                })
                self.event(E.VOICE_ASSISTANT_RUN_END)
                ended = True
                await future
        except asyncio.CancelledError:
            if self.cancel:
                self.cancel.set()
            raise
        except Exception:
            logger.exception("Satellite %s turn failed", self.config.satellite_id)
            if self.client and not ended:
                self.event(E.VOICE_ASSISTANT_ERROR, {
                    "code": "assistant-error", "message": "The assistant could not complete the request."
                })
        finally:
            if self.client and not ended:
                try:
                    self.event(E.VOICE_ASSISTANT_RUN_END)
                except Exception:
                    logger.exception("Could not end satellite %s turn", self.config.satellite_id)
            self.utterance = None
            self.cancel = None
            self.task = None
            self.slots.release()

    def _submit(self, coroutine, timeout):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        try:
            return future.result(timeout)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise TimeoutError("Satellite output timed out") from None

    def transcript(self, text):
        async def send():
            self.event(E.VOICE_ASSISTANT_STT_END, {"text": text})
        self._submit(send(), 5)

    def speak(self, text):
        if len(text) > 4000:
            raise ValueError("Satellite response text is too long")
        audio = synthesize(text, SAMPLE_RATE)
        if not len(audio):
            raise RuntimeError("Piper produced no speech")
        if len(audio) > SAMPLE_RATE * 90:
            raise ValueError("Satellite response audio is too long")
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        self._submit(self.stream_speech(text, pcm), max(10, len(pcm) / 32000 + 10))

    async def stream_speech(self, text, pcm):
        self.event(E.VOICE_ASSISTANT_TTS_START, {"text": text})
        self.event(E.VOICE_ASSISTANT_TTS_STREAM_START)
        start = self.loop.time()
        chunk_bytes = 3200
        try:
            for offset in range(0, len(pcm), chunk_bytes):
                if self.cancel is None or self.cancel.is_set():
                    raise ConnectionError("Satellite turn cancelled")
                self.client.send_voice_assistant_audio(pcm[offset:offset + chunk_bytes])
                ahead = (offset + chunk_bytes) / (SAMPLE_RATE * 2) - (self.loop.time() - start) - 0.3
                if ahead > 0:
                    await asyncio.sleep(ahead)
        finally:
            if self.client:
                self.event(E.VOICE_ASSISTANT_TTS_STREAM_END)

    def alarm(self):
        async def send():
            if self.client is None:
                raise ConnectionError("Satellite is disconnected")
            self.client.send_voice_assistant_timer_event(
                T.VOICE_ASSISTANT_TIMER_FINISHED, str(uuid.uuid4()),
                "Timer", 0, 0, False,
            )
        self._submit(send(), 5)

    async def run(self, shutdown):
        while not shutdown.is_set():
            self.disconnected.clear()

            async def on_stop(expected):
                self.disconnected.set()
                if self.cancel:
                    self.cancel.set()

            try:
                self.client = APIClient(
                    self.config.host, self.config.port, None, noise_psk=self.config.noise_psk
                )
                await asyncio.wait_for(self.client.connect(on_stop=on_stop, login=True), 10)
                self.client.subscribe_voice_assistant(
                    handle_start=self.start_turn, handle_stop=self.stop_turn,
                    handle_audio=self.receive_audio,
                )
                logger.info("Connected to satellite %s; voice subscription requested", self.config.satellite_id)
                while not shutdown.is_set() and not self.disconnected.is_set():
                    await asyncio.sleep(0.2)
            except Exception:
                logger.exception("Satellite %s connection failed", self.config.satellite_id)
            finally:
                if self.cancel:
                    self.cancel.set()
                if self.client:
                    try:
                        await asyncio.wait_for(self.client.disconnect(force=True), 3)
                    except Exception:
                        logger.exception("Error disconnecting satellite %s", self.config.satellite_id)
                self.client = None
            if not shutdown.is_set():
                while self.task is not None and not shutdown.is_set():
                    await asyncio.sleep(0.2)
                await asyncio.sleep(5)


async def _run_satellites(configs, shutdown):
    slots = asyncio.Semaphore(2)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="satellite-turn")
    try:
        satellites = [Satellite(config, slots, executor) for config in configs]
        await asyncio.gather(*(satellite.run(shutdown) for satellite in satellites))
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def start_satellites(configs, shutdown):
    def run():
        try:
            asyncio.run(_run_satellites(configs, shutdown))
        except Exception:
            logger.exception("Satellite service stopped unexpectedly")

    thread = threading.Thread(target=run, name="satellite-service", daemon=True)
    thread.start()
    return thread
