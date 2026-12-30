import asyncio
import concurrent.futures
import json
import threading

import numpy as np
import pytest

import command_handler
import satellite
import satellite_config
import timers
from satellite_config import SatelliteConfig
from turn_context import TurnContext


class FakeClient:
    def __init__(self):
        self.events = []
        self.audio = []
        self.timers = []

    def send_voice_assistant_event(self, event_type, data):
        self.events.append((event_type, data))

    def send_voice_assistant_audio(self, data):
        self.audio.append(data)

    def send_voice_assistant_timer_event(self, *args):
        self.timers.append(args)


def test_satellite_config_validates_and_hides_key(monkeypatch):
    monkeypatch.setenv("SATELLITES", json.dumps([
        {"id": "kitchen", "host": "dot.local", "noise_psk": "secret", "area": "Kitchen"}
    ]))
    config = satellite_config.load_satellites()[0]
    assert config.satellite_id == "kitchen"
    assert config.port == 6053
    assert "secret" not in repr(config)


def test_run_uses_installed_client_constructor_and_subscribes(monkeypatch):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)
    subscribed = []
    shutdown = threading.Event()

    class TestClient(satellite.APIClient):
        async def connect(self, **kwargs):
            pass

        def subscribe_voice_assistant(self, **kwargs):
            subscribed.append(kwargs)
            shutdown.set()

        async def disconnect(self, **kwargs):
            pass

    monkeypatch.setattr(satellite, "APIClient", TestClient)

    async def run():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            unit = satellite.Satellite(SatelliteConfig("one", "127.0.0.1", "key"), asyncio.Semaphore(1), executor)
            await asyncio.wait_for(unit.run(shutdown), 2)
            assert set(subscribed[0]) == {"handle_start", "handle_stop", "handle_audio"}

    asyncio.run(run())


@pytest.mark.parametrize("value", [
    "not-json", "{}", '[{}]', '[{"id":"a","host":"h","noise_psk":"k","port":true}]',
    '[{"id":"a","host":"h","noise_psk":"k"},{"id":"a","host":"h","noise_psk":"k"}]',
])
def test_satellite_config_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("SATELLITES", value)
    with pytest.raises(ValueError):
        satellite_config.load_satellites()


def test_utterance_detects_speech_then_silence(monkeypatch):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)
    utterance = satellite.Utterance(None)
    speech = np.full(satellite.FRAME_SAMPLES, 10000, dtype="<i2").tobytes()
    silence = bytes(satellite.FRAME_SAMPLES * 2)
    assert not utterance.add(speech)
    assert utterance.speech
    for _ in range(8):
        assert not utterance.add(silence)
    assert utterance.add(silence)
    assert utterance.samples().dtype == np.float32


def test_satellite_input_gain_scales_and_clips_pcm(monkeypatch):
    monkeypatch.setattr(satellite, "MIC_INPUT_GAIN", 2.0)
    utterance = satellite.Utterance(None)
    samples = np.array([10000, 20000, -20000], dtype="<i2")

    assert not utterance.add(samples.tobytes())
    np.testing.assert_array_equal(
        np.frombuffer(bytes(utterance.audio), dtype="<i2"),
        np.array([20000, 32767, -32768], dtype="<i2"),
    )


def test_utterance_bounds_and_partial_sample():
    utterance = satellite.Utterance(None)
    with pytest.raises(ValueError):
        utterance.add(b"x")
    assert utterance.add(bytes(satellite.MAX_AUDIO_BYTES + 2))
    assert len(utterance.audio) == satellite.MAX_AUDIO_BYTES


def test_silence_is_not_transcribed(monkeypatch, caplog):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)
    monkeypatch.setattr(satellite, "handle_voice_command", lambda *a, **k: pytest.fail("transcribed silence"))

    async def run():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            unit = satellite.Satellite(SatelliteConfig("one", "host", "key"), asyncio.Semaphore(1), executor)
            unit.client = client = FakeClient()
            await unit.start_turn("", 0, None, None)
            task = unit.task
            await unit.receive_audio(bytes(satellite.SAMPLE_RATE * 2 * 3))
            await asyncio.wait_for(task, 2)
            assert [event for event, _ in client.events][-2:] == [
                satellite.E.VOICE_ASSISTANT_ERROR, satellite.E.VOICE_ASSISTANT_RUN_END
            ]
            assert client.events[-2][1]["code"] == "no-speech"

    asyncio.run(run())
    assert "Satellite one detected no speech" in caplog.text


def test_media_default_does_not_override_named_player():
    from intents.deterministic_intents import parse_intent_deterministic

    devices = [
        {"entity_id": "media_player.kitchen", "name": "Kitchen", "platform": "music_assistant"},
        {"entity_id": "media_player.lounge", "name": "Lounge", "platform": "music_assistant"},
    ]
    default = {"default_media_player": "media_player.kitchen"}
    assert parse_intent_deterministic("pause music", devices, **default)["media_control_entity_id"] == "media_player.kitchen"
    assert parse_intent_deterministic("pause the lounge", devices, **default)["media_control_entity_id"] == "media_player.lounge"


def test_satellite_turn_streams_reply_and_releases_capacity(monkeypatch):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)
    monkeypatch.setattr(satellite, "synthesize", lambda text, rate: np.ones(1600, dtype=np.float32))
    seen = []

    def handle(_device, _noise, *, shutdown_event, audio_data, context):
        seen.append((context.satellite_id, context.area, audio_data.copy()))
        context.transcript("hello")
        context.speak("Hello")

    monkeypatch.setattr(satellite, "handle_voice_command", handle)

    async def run():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            slots = asyncio.Semaphore(1)
            unit = satellite.Satellite(
                SatelliteConfig("kitchen", "host", "key", area="Kitchen"), slots, executor
            )
            unit.client = client = FakeClient()
            assert await unit.start_turn("", 0, None, "hey") == 0
            assert await unit.start_turn("", 0, None, "hey") is None
            speech = np.full(satellite.FRAME_SAMPLES, 10000, dtype="<i2").tobytes()
            silence = bytes(satellite.FRAME_SAMPLES * 2)
            await unit.receive_audio(speech)
            for _ in range(9):
                await unit.receive_audio(silence)
            task = unit.task
            await asyncio.wait_for(task, 3)
            assert not slots.locked()
            assert seen[0][:2] == ("kitchen", "Kitchen")
            assert len(seen[0][2]) == 10 * satellite.FRAME_SAMPLES
            kinds = [event for event, _ in client.events]
            assert kinds == [
                satellite.E.VOICE_ASSISTANT_RUN_START,
                satellite.E.VOICE_ASSISTANT_STT_START,
                satellite.E.VOICE_ASSISTANT_STT_VAD_START,
                satellite.E.VOICE_ASSISTANT_STT_VAD_END,
                satellite.E.VOICE_ASSISTANT_STT_END,
                satellite.E.VOICE_ASSISTANT_TTS_START,
                satellite.E.VOICE_ASSISTANT_TTS_STREAM_START,
                satellite.E.VOICE_ASSISTANT_TTS_STREAM_END,
                satellite.E.VOICE_ASSISTANT_RUN_END,
            ]
            assert len(b"".join(client.audio)) == 3200

    asyncio.run(run())


def test_aborted_stream_releases_capacity_without_processing(monkeypatch):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)
    called = []
    monkeypatch.setattr(satellite, "handle_voice_command", lambda *a, **k: called.append(True))

    async def run():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            slots = asyncio.Semaphore(1)
            unit = satellite.Satellite(SatelliteConfig("one", "host", "key"), slots, executor)
            unit.client = FakeClient()
            await unit.start_turn("", 0, None, None)
            task = unit.task
            await unit.stop_turn(True)
            await asyncio.wait_for(task, 2)
            assert not slots.locked()
            assert not called

    asyncio.run(run())


def test_stalled_stream_reports_error_and_releases_capacity(monkeypatch):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)
    monkeypatch.setattr(satellite, "IDLE_TIMEOUT", 0.01)
    monkeypatch.setattr(satellite, "handle_voice_command", lambda *a, **k: pytest.fail("processed stalled stream"))

    async def run():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            slots = asyncio.Semaphore(1)
            unit = satellite.Satellite(SatelliteConfig("one", "host", "key"), slots, executor)
            unit.client = client = FakeClient()
            await unit.start_turn("", 0, None, None)
            await asyncio.wait_for(unit.task, 2)
            assert not slots.locked()
            assert client.events[-2][0] == satellite.E.VOICE_ASSISTANT_ERROR
            assert client.events[-1][0] == satellite.E.VOICE_ASSISTANT_RUN_END

    asyncio.run(run())


def test_bad_audio_cancels_turn_and_global_capacity_is_shared(monkeypatch):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)
    monkeypatch.setattr(satellite, "handle_voice_command", lambda *a, **k: pytest.fail("processed invalid stream"))

    async def run():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            slots = asyncio.Semaphore(1)
            first = satellite.Satellite(SatelliteConfig("one", "host", "key"), slots, executor)
            second = satellite.Satellite(SatelliteConfig("two", "host", "key"), slots, executor)
            first.client = FakeClient()
            second.client = FakeClient()
            assert await first.start_turn("", 0, None, None) == 0
            assert await second.start_turn("", 0, None, None) is None
            task = first.task
            await first.receive_audio(b"x")
            await asyncio.wait_for(task, 2)
            assert first.client.events[-2][1]["code"] == "invalid-audio"
            assert await second.start_turn("", 0, None, None) == 0
            task = second.task
            await second.stop_turn(True)
            await asyncio.wait_for(task, 2)

    asyncio.run(run())


def test_timed_out_worker_retains_capacity_until_it_finishes(monkeypatch):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)
    monkeypatch.setattr(satellite, "MAX_TURN_SECONDS", 0.01)
    release = threading.Event()
    monkeypatch.setattr(satellite, "handle_voice_command", lambda *a, **k: release.wait(2))

    async def run():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            slots = asyncio.Semaphore(1)
            unit = satellite.Satellite(SatelliteConfig("one", "host", "key"), slots, executor)
            unit.client = client = FakeClient()
            await unit.start_turn("", 0, None, None)
            task = unit.task
            await unit.receive_audio(np.full(satellite.FRAME_SAMPLES, 10000, dtype="<i2").tobytes())
            await unit.stop_turn(False)
            try:
                await asyncio.sleep(0.1)
                assert slots.locked()
                assert unit.cancel.is_set()
                assert [e for e, _ in client.events].count(satellite.E.VOICE_ASSISTANT_RUN_END) == 1
            finally:
                release.set()
            await asyncio.wait_for(task, 2)
            assert not slots.locked()
            assert [e for e, _ in client.events].count(satellite.E.VOICE_ASSISTANT_RUN_END) == 1

    asyncio.run(run())


def test_satellite_alarm_sends_native_timer_event(monkeypatch):
    monkeypatch.setattr(satellite, "COMMAND_VAD_THRESHOLD", 0)

    async def run():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            unit = satellite.Satellite(SatelliteConfig("one", "host", "key"), asyncio.Semaphore(1), executor)
            unit.client = client = FakeClient()
            await asyncio.get_running_loop().run_in_executor(executor, unit.alarm)
            assert client.timers[0][0] == satellite.T.VOICE_ASSISTANT_TIMER_FINISHED

    asyncio.run(run())


def test_satellite_commands_use_own_output_and_context(monkeypatch):
    replies, transcripts, alarms = [], [], []
    context = TurnContext("kitchen", replies.append, lambda: alarms.append(True), transcripts.append, "Kitchen")
    monkeypatch.setattr(command_handler, "fetch_ha_devices", lambda: [
        {"name": "Lamp", "entity_id": "light.other", "area": "Bedroom"},
        {"name": "Lamp", "entity_id": "light.kitchen", "area": "Kitchen"},
    ])
    monkeypatch.setattr(command_handler, "transcribe_audio", lambda *_a, **_kw: "turn on lamp")
    parsed = []
    monkeypatch.setattr(command_handler, "parse_intent", lambda text, devices: (
        parsed.append(devices) or {"timer_action": "HassStartTimer", "timer_seconds": 10}
    ))
    monkeypatch.setattr(command_handler, "handle_timer_intent", lambda intent, owner, alarm: owner)
    monkeypatch.setattr(command_handler, "speak", lambda text: pytest.fail("used local output"))
    command_handler.handle_voice_command(None, 0, audio_data=np.ones(10), context=context)
    assert transcripts == ["turn on lamp"]
    assert replies == ["kitchen"]
    assert parsed[0][0]["area"] == "Kitchen"


def test_satellite_timer_namespace_and_alarm_isolation(monkeypatch):
    monkeypatch.setattr(timers, "_timers", [])
    monkeypatch.setattr(timers, "_satellite_alarms", {})
    monkeypatch.setattr(timers, "_schedule", lambda timer, seconds: timer.update(
        handle=type("Handle", (), {"cancel": lambda self: None})(),
        end=10**12, paused_remaining=None,
    ))
    event = {"timer_action": "HassStartTimer", "timer_seconds": 30}
    assert "timer set" in timers.handle_timer_intent(event, "one", lambda: None)
    assert "timer set" in timers.handle_timer_intent(event, "two", lambda: None)
    assert timers._timers[0]["number"] == timers._timers[1]["number"] == 1
    assert timers.handle_timer_intent({"timer_action": "HassCancelAllTimers"}, "one") == "Cancelled all timers."
    assert [timer["owner"] for timer in timers._timers] == ["two"]


def test_simultaneous_satellite_alarm_stop_is_scoped(monkeypatch):
    monkeypatch.setattr(timers, "_timers", [])
    monkeypatch.setattr(timers, "_satellite_alarms", {})
    fired_one, fired_two = threading.Event(), threading.Event()
    one = {"owner": "one", "name": None, "alarm": fired_one.set}
    two = {"owner": "two", "name": None, "alarm": fired_two.set}
    timers._timers.extend([one, two])
    threads = [threading.Thread(target=timers._fire, args=(timer,)) for timer in (one, two)]
    for thread in threads:
        thread.start()
    try:
        assert fired_one.wait(1) and fired_two.wait(1)
        assert timers.is_stop_command("stop", "one")
        assert timers.stop_alarm("one")
        assert timers.is_stop_command("stop", "two")
        assert timers.stop_alarm("two")
    finally:
        for thread in threads:
            thread.join(timeout=2)
    assert all(not thread.is_alive() for thread in threads)
