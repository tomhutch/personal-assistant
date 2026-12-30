import logging
import sounddevice as sd
import numpy as np
import numpy.typing as npt
import threading
import queue
import time
from collections import deque
from openwakeword.model import Model
from openwakeword.vad import VAD
from config import (
    SAMPLE_RATE,
    MIC_INPUT_GAIN,
    COMMAND_MAX_DURATION,
    COMMAND_SPEECH_MULTIPLIER,
    COMMAND_VAD_THRESHOLD,
    COMMAND_MIN_SPEECH_RMS,
    COMMAND_SILENCE_DURATION,
    WAKE_WORD_MODEL,
    WAKE_WORD_CONFIDENCE_THRESHOLD,
    WAKE_WORD_ENABLE_SPEEX_NOISE_SUPPRESSION,
    WAKE_WORD_VAD_THRESHOLD,
)

logger = logging.getLogger(__name__)


def apply_input_gain(samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return np.clip(samples * MIC_INPUT_GAIN, -1.0, 1.0)


class BufferedAudioStream:
    """Read command audio from an existing microphone stream."""

    def __init__(
        self, audio_queue: queue.Queue, prefix: npt.NDArray[np.float32]
    ):
        self._audio_queue = audio_queue
        self.prefix = prefix
        self._pending = np.array([], dtype=np.float32)

    def read(self, samples: int, cancel_event=None, shutdown_event=None):
        deadline = time.monotonic() + 2.0
        while len(self._pending) < samples:
            if (cancel_event and cancel_event.is_set()) or (
                shutdown_event and shutdown_event.is_set()
            ):
                return None
            try:
                block = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Microphone audio stream stalled while recording")
                continue
            self._pending = np.concatenate((self._pending, block))
            deadline = time.monotonic() + 2.0
        result, self._pending = self._pending[:samples], self._pending[samples:]
        return result


class WakeWordManager:
    """Encapsulates the audio queue and wake-word model state."""
    
    def __init__(self):
        self.audio_queue = queue.Queue()
        self._oww_model = None
        self._recent_chunks = deque(maxlen=5)
        self._command_prefix = np.array([], dtype=np.float32)

    def push_audio_chunk(self, chunk):
        self.audio_queue.put(chunk)

    def clear_queue(self):
        while not self.audio_queue.empty():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                break
        self._recent_chunks.clear()
        self._command_prefix = np.array([], dtype=np.float32)

    def command_audio_stream(self) -> BufferedAudioStream:
        return BufferedAudioStream(self.audio_queue, self._command_prefix)

    def get_wakeword_model(self):
        if self._oww_model is None:
            logger.info("📦 [openWakeWord] Initializing and loading model '%s'...", WAKE_WORD_MODEL)
            try:
                self._oww_model = Model(
                    wakeword_models=[WAKE_WORD_MODEL],
                    enable_speex_noise_suppression=WAKE_WORD_ENABLE_SPEEX_NOISE_SUPPRESSION,
                    vad_threshold=WAKE_WORD_VAD_THRESHOLD,
                )
                logger.info("✅ [openWakeWord] Model loaded successfully!")
            except Exception as e:
                logger.error("❌ [openWakeWord] Failed to load model: %s", e, exc_info=True)
                raise e
        return self._oww_model

    def listen_for_wake_word(self, rolling_buffer, shutdown_event=None):
        if shutdown_event is None:
            class DummyEvent:
                def is_set(self): return False
            shutdown_event = DummyEvent()

        model = self.get_wakeword_model()
        logger.debug("💤 Listening for wake word ('%s') [openWakeWord Active]...", WAKE_WORD_MODEL)
        
        while not shutdown_event.is_set():
            try:
                audio_chunk = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                return False, 0.001
                
            if shutdown_event.is_set():
                break
                
            self._recent_chunks.append(audio_chunk)
            audio_int16 = (audio_chunk * 32767).astype(np.int16)
            score = model.predict(audio_int16)[WAKE_WORD_MODEL]
            
            logger.debug("Wake word score ('%s'): %.4f", WAKE_WORD_MODEL, score)
            
            if score >= WAKE_WORD_CONFIDENCE_THRESHOLD:
                logger.info("✨ Wake word '%s' detected! Confidence: %.2f", WAKE_WORD_MODEL, score)
                self._command_prefix = np.concatenate(list(self._recent_chunks))
                model.reset()
                return True, 0.001
                
        return False, 0.001

def find_input_device():
    try:
        devices = sd.query_devices()
        logger.debug(f"available sounddevice devices: {devices}")
    except Exception:
        logger.error("Failed to query PortAudio devices", exc_info=True)
        return None

    input_devices = [
        (global_idx, dev) for global_idx, dev in enumerate(devices)
        if dev["max_input_channels"] > 0
    ]

    for idx, dev in input_devices:
        name = dev["name"].lower()
        if "usb" in name and "hw:" not in name and "loopback" not in name and ".monitor" not in name:
            return idx

    for idx, dev in input_devices:
        name = dev["name"].lower()
        if "hw:" not in name and "loopback" not in name and ".monitor" not in name:
            return idx

    return None

def record_utterance(
    input_device, noise_floor, cancel_event=None, *,
    audio_stream: BufferedAudioStream | None = None, shutdown_event=None,
):
    logger.debug("🎤 Command mode active. Speak your command...")
    speech_threshold = max(noise_floor * COMMAND_SPEECH_MULTIPLIER, COMMAND_MIN_SPEECH_RMS)
    chunks = [audio_stream.prefix] if audio_stream is not None and len(audio_stream.prefix) else []
    chunk_duration = 0.12 if COMMAND_VAD_THRESHOLD > 0 else 0.1
    chunk_samples = int(SAMPLE_RATE * chunk_duration)
    max_samples = int(SAMPLE_RATE * COMMAND_MAX_DURATION)
    silence_samples = int(SAMPLE_RATE * COMMAND_SILENCE_DURATION)
    start_timeout_samples = int(SAMPLE_RATE * 3.0)
    total_samples = 0
    speech_detected = False
    quiet_samples = 0

    if input_device is None and audio_stream is None:
        logger.error("❌ No usable audio input device found; cannot record utterance.")
        return np.array([], dtype=np.float32)
    if cancel_event and cancel_event.is_set():
        return np.array([], dtype=np.float32)

    vad = VAD() if COMMAND_VAD_THRESHOLD > 0 else None
    if vad:
        logger.debug("Command speech VAD threshold: %.4f", COMMAND_VAD_THRESHOLD)
    else:
        logger.debug("Command speech RMS threshold: %.4f", speech_threshold)
    def cancelled():
        return (cancel_event and cancel_event.is_set()) or (
            shutdown_event and shutdown_event.is_set()
        )

    def capture(read_block):
        nonlocal total_samples, speech_detected, quiet_samples
        while (
            total_samples < max_samples
            and not cancelled()
        ):
            block = read_block(min(chunk_samples, max_samples - total_samples))
            if block is None:
                break
            chunks.append(block)
            total_samples += len(block)
            
            if vad:
                audio_int16 = (np.clip(block, -1.0, 1.0) * 32767).astype(np.int16)
                frame_size = 480
                padding = -len(audio_int16) % frame_size
                if padding:
                    audio_int16 = np.pad(audio_int16, (0, padding))
                speech_active = vad.predict(audio_int16, frame_size=frame_size) >= COMMAND_VAD_THRESHOLD
            else:
                rms = np.sqrt(np.mean(block**2))
                speech_active = rms > speech_threshold
            if speech_active:
                speech_detected = True
                quiet_samples = 0
            elif speech_detected:
                quiet_samples += len(block)
                if quiet_samples >= silence_samples:
                    logger.debug("Command recording ended after a quiet pause.")
                    break
                
            if not speech_detected and total_samples >= start_timeout_samples:
                logger.debug("Command recording ended: no speech detected.")
                break

    if audio_stream is None:
        with sd.InputStream(device=input_device, samplerate=SAMPLE_RATE, channels=1, dtype='float32') as stream:
            def read_stream(samples):
                audio_block, overflowed = stream.read(samples)
                if overflowed:
                    logger.warning("Audio input overflowed while recording the command.")
                return apply_input_gain(audio_block[:, 0])

            capture(read_stream)
    else:
        capture(lambda samples: audio_stream.read(samples, cancel_event, shutdown_event))

    if total_samples >= max_samples:
        logger.debug("Command recording reached the %.1f second safety limit.", COMMAND_MAX_DURATION)
    if not chunks:
        return np.array([], dtype=np.float32)
    return np.concatenate(chunks, axis=0)

class RollingAudioBuffer:
    def __init__(self, duration_seconds=3.0):
        self.max_samples = int(SAMPLE_RATE * duration_seconds)
        self.buffer = deque()
        self.current_samples = 0
        self.lock = threading.Lock()
        self.total_blocks_received = 0

    def append(self, block):
        with self.lock:
            self.buffer.append(block)
            self.current_samples += len(block)
            self.total_blocks_received += 1
            while self.current_samples > self.max_samples and len(self.buffer) > 1:
                removed = self.buffer.popleft()
                self.current_samples -= len(removed)

    def get_audio(self):
        with self.lock:
            if not self.buffer:
                return np.array([], dtype=np.float32)
            return np.concatenate(list(self.buffer), axis=0)

    def clear(self):
        with self.lock:
            self.buffer.clear()
            self.current_samples = 0
