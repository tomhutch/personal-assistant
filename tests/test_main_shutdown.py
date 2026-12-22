import os
import select
import signal
import subprocess
import sys

import pytest


@pytest.mark.parametrize("level", ["DEBUG", "WARNING"])
def test_esphome_raw_debug_logs_are_suppressed(level):
    script = """
import logging
import main
logging.getLogger("aioesphomeapi.connection").debug("raw audio")
logging.getLogger("aioesphomeapi._frame_helper.base").debug("raw frame")
logging.getLogger("aioesphomeapi.connection").warning("connection warning")
logging.getLogger("satellite").debug("application debug")
"""
    env = os.environ.copy()
    env["LOG_LEVEL"] = level
    result = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
    )
    assert "raw audio" not in result.stderr
    assert "raw frame" not in result.stderr
    assert "connection warning" in result.stderr
    assert ("application debug" in result.stderr) == (level == "DEBUG")


def test_standby_discards_audio_accumulated_during_command(monkeypatch):
    import threading
    from unittest.mock import MagicMock

    import main

    shutdown = threading.Event()
    manager = MagicMock()
    buffer = MagicMock()
    led = MagicMock()
    events = []

    def listen(rolling_buffer, shutdown_event):
        events.append("listen")
        if events.count("listen") == 1:
            return True, 0.001
        shutdown_event.set()
        return False, 0.001

    manager.listen_for_wake_word.side_effect = listen
    manager.clear_queue.side_effect = lambda: events.append("clear_queue")
    buffer.clear.side_effect = lambda: events.append("clear_buffer")
    monkeypatch.setattr(main, "shutdown_event", shutdown)
    monkeypatch.setattr(main, "WakeWordManager", lambda: manager)
    monkeypatch.setattr(main, "RollingAudioBuffer", lambda **kwargs: buffer)
    monkeypatch.setattr(main, "find_input_device", lambda: 0)
    monkeypatch.setattr(main.sd, "query_devices", lambda *args: {"name": "test input"})
    monkeypatch.setattr(main.sd, "InputStream", MagicMock())
    monkeypatch.setattr(main, "LED", lambda: led)
    def handle(*args, **kwargs):
        assert kwargs["audio_stream"] is manager.command_audio_stream.return_value
        events.append("command")

    monkeypatch.setattr(main, "handle_voice_command", handle)

    main.main_loop()

    assert events == ["listen", "command", "clear_queue", "clear_buffer", "listen"]
    led.close.assert_called_once()


@pytest.mark.parametrize("stuck_cleanup", [False, True])
def test_shutdown_completes_even_if_audio_cleanup_hangs(stuck_cleanup):
    script = """
import threading
from unittest.mock import MagicMock
import main

main.SHUTDOWN_GRACE_SECONDS = 0.2
main.find_input_device = lambda: 0
main.sd.query_devices = lambda *args: {"name": "test input"}
main.LED = MagicMock

class WakeWordManager:
    def listen_for_wake_word(self, buffer, shutdown_event):
        print("ready", flush=True)
        shutdown_event.wait()
        return False, 0.001

class InputStream:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if STUCK_CLEANUP:
            threading.Event().wait()

main.WakeWordManager = WakeWordManager
main.sd.InputStream = InputStream
main.run()
""".replace("STUCK_CLEANUP", repr(stuck_cleanup))
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=os.environ.copy(),
    )
    try:
        assert process.stdout is not None
        assert select.select([process.stdout], [], [], 15)[0], "Assistant did not start"
        assert process.stdout.readline().strip() == "ready"
        process.send_signal(signal.SIGINT)
        _, stderr = process.communicate(timeout=10)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()

    if stuck_cleanup:
        assert process.returncode == 1
        assert "Shutdown timed out; forcing exit." in stderr
    else:
        assert process.returncode == 0
        assert "Assistant stopped cleanly." in stderr
        assert "Shutdown timed out" not in stderr
