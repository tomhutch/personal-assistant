from types import SimpleNamespace
import threading
from unittest.mock import MagicMock, patch

import numpy as np

from speech import _select_output_device, play_chime_until, play_listening_sound, speak


@patch("speech.sd.OutputStream")
def test_listening_sound_is_played_on_selected_output(mock_output_stream, monkeypatch):
    monkeypatch.setattr(
        "speech._select_output_device",
        lambda: (1, {"name": "Test Output", "default_samplerate": 24000}),
    )
    stream = mock_output_stream.return_value.__enter__.return_value

    play_listening_sound()

    mock_output_stream.assert_called_once_with(
        device=1, samplerate=24000, channels=1, dtype="float32"
    )
    audio = stream.write.call_args.args[0]
    assert audio.dtype == np.float32
    assert audio.shape == (16384, 1)
    assert np.max(np.abs(audio)) > 0
    assert np.max(np.abs(audio)) <= 1


@patch("speech.sd.OutputStream")
def test_timer_chime_still_plays_until_stopped(mock_output_stream, monkeypatch):
    monkeypatch.setattr(
        "speech._select_output_device",
        lambda: (1, {"name": "Test Output", "default_samplerate": 24000}),
    )
    stop = threading.Event()
    stream = mock_output_stream.return_value.__enter__.return_value
    stream.write.side_effect = lambda _: stop.set()

    play_chime_until(stop)

    stream.write.assert_called_once()
    assert stream.write.call_args.args[0].shape == (2400, 1)


@patch("speech._load_voice")
@patch("speech.sd.OutputStream")
def test_speak_resamples_and_streams_at_output_sample_rate(
    mock_output_stream, mock_load_voice, monkeypatch
):
    monkeypatch.setattr(
        "speech._select_output_device",
        lambda: (1, {"name": "Test Output", "default_samplerate": 48000}),
    )
    audio = np.ones(1000, dtype=np.float32)
    voice = MagicMock()
    voice.config.sample_rate = 22050
    voice.synthesize.return_value = [SimpleNamespace(audio_float_array=audio)]
    mock_load_voice.return_value = voice
    stream = mock_output_stream.return_value.__enter__.return_value

    speak("I couldn't access Home Assistant.")

    mock_output_stream.assert_called_once_with(
        device=1,
        samplerate=48000,
        channels=1,
        dtype="float32",
    )
    voice.synthesize.assert_called_once_with("I couldn't access Home Assistant.")
    written_audio = stream.write.call_args_list[0].args[0]
    assert written_audio[0, 0] != 0
    assert np.max(np.abs(written_audio)) <= 1
    stream.write.assert_called_once()


@patch("speech.sd.query_devices")
@patch("speech.sd.query_hostapis")
def test_select_output_device_prefers_matching_pulseaudio_sink(
    mock_query_hostapis, mock_query_devices, monkeypatch
):
    monkeypatch.setattr("speech.PIPER_OUTPUT_DEVICE", "Anker PowerConf S330")
    mock_query_devices.return_value = [
        {
            "name": "Anker PowerConf S330: USB Audio (hw:1,0)",
            "max_output_channels": 2,
            "hostapi": 0,
            "default_samplerate": 48000,
        },
        {
            "name": "alsa_output.usb-ANKER_Anker_PowerConf_S330.analog-stereo",
            "max_output_channels": 2,
            "hostapi": 1,
            "default_samplerate": 44100,
        },
    ]
    mock_query_hostapis.return_value = [{"name": "ALSA"}, {"name": "PulseAudio"}]

    index, device = _select_output_device()

    assert index == 1
    assert "analog-stereo" in device["name"]


@patch("speech.sd.query_devices")
def test_select_output_device_uses_system_default_when_unset(
    mock_query_devices, monkeypatch, caplog
):
    default_device = {
        "name": "default",
        "index": 25,
        "default_samplerate": 44100,
    }
    monkeypatch.setattr("speech.PIPER_OUTPUT_DEVICE", "")
    monkeypatch.setattr("speech.sys.platform", "linux")
    mock_query_devices.side_effect = [[], default_device]

    index, device = _select_output_device()

    assert index == 25
    assert device is default_device
    mock_query_devices.assert_any_call()
    assert mock_query_devices.call_count == 2
    mock_query_devices.assert_called_with(kind="output")
    assert "Configured Piper output device" not in caplog.text


@patch("speech.sd.query_devices")
def test_select_output_device_on_macos_uses_core_audio_default(
    mock_query_devices, monkeypatch
):
    default_device = {
        "name": "MacBook Pro Speakers",
        "index": 2,
        "default_samplerate": 48000,
    }
    monkeypatch.setattr("speech.PIPER_OUTPUT_DEVICE", "")
    monkeypatch.setattr("speech.sys.platform", "darwin")
    mock_query_devices.return_value = default_device

    index, device = _select_output_device()

    assert index == 2
    assert device is default_device
    mock_query_devices.assert_called_once_with(kind="output")


@patch("speech.sd.query_devices")
@patch("speech.sd.query_hostapis")
def test_select_output_device_auto_prefers_usb_pulseaudio_alias(
    mock_query_hostapis, mock_query_devices, monkeypatch
):
    monkeypatch.setattr("speech.PIPER_OUTPUT_DEVICE", "")
    monkeypatch.setattr("speech.sys.platform", "linux")
    mock_query_devices.side_effect = [[
        {
            "name": "Anker PowerConf S330: USB Audio (hw:1,0)",
            "max_output_channels": 2,
            "hostapi": 0,
            "default_samplerate": 48000,
        },
        {
            "name": "alsa_output.usb-ANKER_Anker_PowerConf_S330.analog-stereo",
            "max_output_channels": 2,
            "hostapi": 1,
            "default_samplerate": 44100,
        },
        {
            "name": "alsa_output.platform-snd_aloop.0.monitor",
            "max_output_channels": 2,
            "hostapi": 1,
            "default_samplerate": 44100,
        },
    ]]
    mock_query_hostapis.return_value = [{"name": "ALSA"}, {"name": "PulseAudio"}]

    index, device = _select_output_device()

    assert index == 1
    assert "analog-stereo" in device["name"]