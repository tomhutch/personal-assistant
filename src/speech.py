import logging
import math
import re
import sys
import threading
import time
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from config import PIPER_OUTPUT_DEVICE, PIPER_VOICE_MODEL

logger = logging.getLogger(__name__)
_voice_lock = threading.Lock()


@lru_cache(maxsize=1)
def _load_voice(model_path: str):
    from piper import PiperVoice

    return PiperVoice.load(model_path)


def _resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return audio

    divisor = math.gcd(source_rate, target_rate)
    resampled_audio = resample_poly(
        audio,
        up=target_rate // divisor,
        down=source_rate // divisor,
    ).astype(np.float32)
    return np.clip(resampled_audio, -1.0, 1.0)


def _select_output_device():
    def prefer_pulseaudio(matches):
        if not matches:
            return None
        hostapis = sd.query_hostapis()
        return next(
            (
                (index, device)
                for index, device in matches
                if "pulse" in hostapis[device["hostapi"]]["name"].casefold()
            ),
            matches[0],
        )

    configured_name = re.sub(r"[^a-z0-9]", "", PIPER_OUTPUT_DEVICE.casefold())
    if sys.platform == "darwin" and not configured_name:
        device = sd.query_devices(kind="output")
        return int(device["index"]), device

    devices = sd.query_devices()
    output_devices = [
        (index, device)
        for index, device in enumerate(devices)
        if device["max_output_channels"] > 0
    ]

    if configured_name:
        matches = [
            (index, device) for index, device in output_devices
            if configured_name in re.sub(r"[^a-z0-9]", "", device["name"].casefold())
        ]
        if matches:
            return prefer_pulseaudio(matches)

        logger.warning(
            "Configured Piper output device '%s' was not found; selecting automatically.",
            PIPER_OUTPUT_DEVICE,
        )

    def is_non_hardware_output(device):
        name = device["name"].casefold()
        return "hw:" not in name and "loopback" not in name and ".monitor" not in name

    usb_outputs = [
        (index, device)
        for index, device in output_devices
        if "usb" in device["name"].casefold() and is_non_hardware_output(device)
    ]
    if usb_outputs:
        return prefer_pulseaudio(usb_outputs)

    other_outputs = [
        (index, device)
        for index, device in output_devices
        if is_non_hardware_output(device)
    ]
    pulseaudio_output = prefer_pulseaudio(other_outputs)
    if pulseaudio_output:
        return pulseaudio_output

    device = sd.query_devices(kind="output")
    return int(device["index"]), device


def speak(text: str):
    output_index, output_device = _select_output_device()
    output_rate = int(output_device["default_samplerate"])
    logger.debug(
        "Piper TTS output device: %s (index %s, %d Hz)",
        output_device["name"],
        output_index,
        output_rate,
    )
    audio = synthesize(text, output_rate)
    if not len(audio):
        return

    with sd.OutputStream(
        device=output_index,
        samplerate=output_rate,
        channels=1,
        dtype="float32",
    ) as stream:
        stream.write(audio.reshape(-1, 1))


def synthesize(text: str, output_rate: int) -> np.ndarray:
    model_path = Path(PIPER_VOICE_MODEL).expanduser().resolve()
    with _voice_lock:
        voice = _load_voice(str(model_path))
        audio_chunks = [chunk.audio_float_array for chunk in voice.synthesize(text)]
        source_rate = voice.config.sample_rate
    if not audio_chunks:
        logger.warning("Piper produced no speech audio")
        return np.array([], dtype=np.float32)
    return _resample_audio(np.concatenate(audio_chunks), source_rate, output_rate)



def _sound_path(filename: str) -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here / "sounds", here.parent / "sounds"):
        if (candidate / filename).is_file():
            return candidate / filename
    raise FileNotFoundError(f"sounds/{filename} not found")


def _load_sound(filename: str) -> tuple[np.ndarray, int]:
    with wave.open(str(_sound_path(filename)), "rb") as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width not in (1, 2, 4):
        raise ValueError(f"Unsupported sample width in {filename}: {width}")
    dtype, scale = {1: (np.uint8, 128.0), 2: (np.int16, 32768.0), 4: (np.int32, 2147483648.0)}[width]
    audio = np.frombuffer(frames, dtype=dtype).astype(np.float32)
    if width == 1:
        audio -= 128.0
    audio = audio.reshape(-1, channels).mean(axis=1) / scale
    return audio, rate


def _prepare_sound(filename: str) -> tuple[np.ndarray, int, int]:
    audio, rate = _load_sound(filename)
    output_index, output_device = _select_output_device()
    output_rate = int(output_device["default_samplerate"])
    audio = _resample_audio(audio, rate, output_rate).reshape(-1, 1)
    return audio, output_index, output_rate


def play_listening_sound():
    audio, output_index, output_rate = _prepare_sound("listening.wav")
    with sd.OutputStream(
        device=output_index, samplerate=output_rate, channels=1, dtype="float32"
    ) as stream:
        stream.write(audio)


def play_chime_until(stop_event, max_seconds: float = 60.0):
    """Repeat the chime until stop_event is set or max_seconds elapses."""
    audio, output_index, output_rate = _prepare_sound("chime.wav")
    block = max(1, output_rate // 10)
    silence = np.zeros((output_rate, 1), dtype=np.float32)

    deadline = time.monotonic() + max_seconds
    with sd.OutputStream(
        device=output_index, samplerate=output_rate, channels=1, dtype="float32"
    ) as stream:
        while not stop_event.is_set() and time.monotonic() < deadline:
            for clip in (audio, silence):
                for start in range(0, len(clip), block):
                    if stop_event.is_set() or time.monotonic() >= deadline:
                        return
                    stream.write(clip[start:start + block])
