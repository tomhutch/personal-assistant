import pytest
import logging
from unittest.mock import MagicMock, patch
import numpy as np
from command_handler import handle_voice_command
from led import AssistantState

class TestHandleVoiceCommand:
    @pytest.fixture(autouse=True)
    def mock_failure_announcement(self, monkeypatch):
        self.announce_problem = MagicMock()
        monkeypatch.setattr("command_handler._announce_problem", self.announce_problem)
        monkeypatch.setattr("command_handler.play_listening_sound", MagicMock())
        return self.announce_problem

    def test_listening_sound_finishes_before_recording(self, monkeypatch):
        events = []
        monkeypatch.setattr("command_handler.play_listening_sound", lambda: events.append("cue"))
        monkeypatch.setattr(
            "command_handler._fetch_devices_while_recording",
            lambda *args: (events.append("record") or np.array([], dtype=np.float32), []),
        )

        handle_voice_command(0, 0.001)

        assert events == ["cue", "record"]

    def test_buffered_audio_is_forwarded_after_listening_sound(self, monkeypatch):
        from queue import Queue

        from audio import BufferedAudioStream

        audio_queue = Queue()
        prefix = np.array([0.1], dtype=np.float32)
        audio_stream = BufferedAudioStream(audio_queue, prefix)
        speech = np.array([0.2], dtype=np.float32)
        monkeypatch.setattr(
            "command_handler.play_listening_sound",
            lambda: audio_queue.put(speech),
        )
        monkeypatch.setattr("command_handler.fetch_ha_devices", lambda: [])
        record = MagicMock(return_value=np.array([], dtype=np.float32))
        monkeypatch.setattr("command_handler.record_utterance", record)

        handle_voice_command(0, 0.001, audio_stream=audio_stream)

        assert record.call_args.kwargs["audio_stream"] is audio_stream
        np.testing.assert_array_equal(audio_stream.prefix, prefix)
        np.testing.assert_array_equal(audio_stream.read(len(speech)), speech)

    def test_listening_sound_failure_is_logged_and_recording_continues(self, monkeypatch, caplog):
        cue = MagicMock(side_effect=RuntimeError("output unavailable"))
        recording = MagicMock(return_value=(np.array([], dtype=np.float32), []))
        monkeypatch.setattr("command_handler.play_listening_sound", cue)
        monkeypatch.setattr("command_handler._fetch_devices_while_recording", recording)

        handle_voice_command(0, 0.001)

        assert "Could not play listening sound." in caplog.text
        assert "output unavailable" in caplog.text
        recording.assert_called_once_with(0, 0.001)

    def test_shutdown_during_listening_sound_skips_recording(self, monkeypatch):
        import threading

        shutdown = threading.Event()
        recording = MagicMock()
        monkeypatch.setattr("command_handler.play_listening_sound", shutdown.set)
        monkeypatch.setattr("command_handler._fetch_devices_while_recording", recording)

        handle_voice_command(0, 0.001, shutdown_event=shutdown)

        recording.assert_not_called()

    def test_whisper_prompt_includes_timer_vocabulary_and_device_names(self, monkeypatch):
        devices = [{"entity_id": "media_player.sonos", "name": "Sonos", "area": "Kitchen"}]
        monkeypatch.setattr("command_handler.fetch_ha_devices", lambda: devices)
        monkeypatch.setattr("command_handler.record_utterance", lambda *args: np.zeros(16000, dtype=np.float32))
        transcribe = MagicMock(return_value="stop the timer")
        monkeypatch.setattr("command_handler.transcribe_audio", transcribe)
        monkeypatch.setattr("command_handler.is_stop_command", lambda transcript: True)
        stop = MagicMock()
        monkeypatch.setattr("command_handler.stop_alarm", stop)

        handle_voice_command(0, noise_floor=0.001)

        prompt = transcribe.call_args.kwargs["prompt"]
        assert "Stop the timer." in prompt
        assert "Set a timer." in prompt
        assert "Turn on. Turn off." in prompt
        assert "Sonos in Kitchen" in prompt
        stop.assert_called_once_with()

    @pytest.mark.parametrize("transcript", ["Set Sonos Volume to 30%.", "Sonos volume to 30%.", "Sonos Volumes to 30%."])
    def test_volume_command_targets_music_assistant_silently(self, monkeypatch, transcript):
        devices = [
            {"entity_id": "media_player.sonos", "name": "Sonos", "platform": "sonos"},
            {"entity_id": "media_player.ma_sonos", "name": "Sonos", "platform": "music_assistant"},
        ]
        monkeypatch.setattr("command_handler.fetch_ha_devices", lambda: devices)
        monkeypatch.setattr("command_handler.record_utterance", lambda *args: np.zeros(16000, dtype=np.float32))
        monkeypatch.setattr("command_handler.transcribe_audio", lambda *args, **kwargs: transcript)
        control = MagicMock(return_value=True)
        speak = MagicMock()
        conversation = MagicMock()
        monkeypatch.setattr("command_handler.control_music_assistant_player", control)
        monkeypatch.setattr("command_handler.speak", speak)
        monkeypatch.setattr("command_handler.process_ha_conversation", conversation)
        handle_voice_command(0, noise_floor=0.001)
        control.assert_called_once_with("media_player.ma_sonos", "volume_set", {"volume_level": 0.3})
        conversation.assert_not_called()
        speak.assert_not_called()

    @pytest.mark.parametrize(("result", "spoken"), [
        (True, None),
        (False, "Sorry, I couldn't control that speaker."),
        (None, "I sent the music command, but couldn't confirm whether it completed."),
    ])
    @pytest.mark.parametrize("transcript", ["Pause, Sonos.", "Stop Sonos."])
    def test_pause_duplicate_sonos_targets_music_assistant(self, monkeypatch, result, spoken, transcript):
        devices = [
            {"entity_id": "media_player.sonos", "name": "Sonos", "platform": "sonos"},
            {"entity_id": "media_player.ma_sonos", "name": "Sonos", "platform": "music_assistant"},
        ]
        monkeypatch.setattr("command_handler.fetch_ha_devices", lambda: devices)
        monkeypatch.setattr("command_handler.record_utterance", lambda *args: np.zeros(16000, dtype=np.float32))
        monkeypatch.setattr("command_handler.transcribe_audio", lambda *args, **kwargs: transcript)
        control = MagicMock(return_value=result)
        speak = MagicMock()
        conversation = MagicMock()
        monkeypatch.setattr("command_handler.control_music_assistant_player", control)
        monkeypatch.setattr("command_handler.speak", speak)
        monkeypatch.setattr("command_handler.process_ha_conversation", conversation)
        led = MagicMock()

        handle_voice_command(0, noise_floor=0.001, led=led)

        control.assert_called_once_with("media_player.ma_sonos", "media_pause")
        conversation.assert_not_called()
        speak.assert_not_called()
        if result is True:
            self.announce_problem.assert_not_called()
            assert led.set_state.call_args.args[0] == AssistantState.SUCCESS
        else:
            self.announce_problem.assert_called_once_with(spoken)
            assert led.set_state.call_args.args[0] == AssistantState.FAILURE

    @pytest.mark.parametrize("enabled", [True, False])
    def test_transcript_logging_respects_setting(self, monkeypatch, caplog, enabled):
        monkeypatch.setattr("command_handler.LOG_TRANSCRIPTS", enabled)
        monkeypatch.setattr("command_handler.fetch_ha_devices", lambda: [])
        monkeypatch.setattr(
            "command_handler.record_utterance",
            lambda *args: np.zeros(16000, dtype=np.float32),
        )
        monkeypatch.setattr(
            "command_handler.transcribe_audio", lambda *args, **kwargs: "Unrecognized unusual phrase."
        )
        monkeypatch.setattr("command_handler.is_stop_command", lambda transcript: False)
        monkeypatch.setattr("command_handler.parse_intent", lambda *args: None)
        caplog.set_level(logging.DEBUG)

        handle_voice_command(0, noise_floor=0.001)

        transcript_logs = [
            record for record in caplog.records
            if "Unrecognized unusual phrase." in record.getMessage()
        ]
        if enabled:
            assert len(transcript_logs) == 1
            assert transcript_logs[0].levelno == logging.INFO
        else:
            assert transcript_logs == []

    @patch("command_handler.speak")
    @patch("command_handler.process_ha_conversation", create=True)
    @patch("command_handler.parse_intent")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_conversation_intent_speaks_home_assistant_response(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_parse,
        mock_process_conversation, mock_speak,
    ):
        mock_fetch_devices.return_value = []
        mock_record.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.return_value = "what is the weather like"
        mock_parse.return_value = {"conversation_text": "what is the weather like"}
        mock_process_conversation.return_value = {
            "response": {
                "speech": {"plain": {"speech": "The weather is clear."}}
            }
        }

        handle_voice_command(0, noise_floor=0.001)

        mock_process_conversation.assert_called_once_with("what is the weather like")
        mock_speak.assert_called_once_with("The weather is clear.")

    @patch("command_handler.speak")
    @patch("command_handler.get_ha_weather_forecast", create=True)
    @patch("command_handler.parse_intent")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_weather_query_speaks_daily_forecast(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_parse,
        mock_get_forecast, mock_speak,
    ):
        mock_fetch_devices.return_value = [
            {"entity_id": "weather.forecast_home", "name": "Home"}
        ]
        mock_record.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.return_value = "What's the weather?"
        mock_parse.return_value = {
            "weather_entity_id": "weather.forecast_home",
            "weather_name": "Home",
        }
        mock_get_forecast.return_value = {
            "condition": "sunny",
            "temperature": 20,
            "templow": 10,
            "temperature_unit": "°C",
        }

        handle_voice_command(0, noise_floor=0.001)

        mock_get_forecast.assert_called_once_with("weather.forecast_home")
        mock_speak.assert_called_once_with(
            "Today's forecast for Home is sunny, high 20 °C and low 10 °C."
        )

    @patch("command_handler.speak")
    @patch("command_handler.get_ha_todo_items", create=True)
    @patch("command_handler.parse_intent")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_todo_query_speaks_list_items(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_parse,
        mock_get_items, mock_speak,
    ):
        mock_fetch_devices.return_value = [
            {"entity_id": "todo.shopping_list", "name": "Shopping List"}
        ]
        mock_record.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.return_value = "what's on the shopping list"
        mock_parse.return_value = {
            "todo_items_entity_id": "todo.shopping_list",
            "todo_list_name": "Shopping List",
        }
        mock_get_items.return_value = [
            {"summary": "Apples", "status": "needs_action"},
            {"summary": "Bread", "status": "needs_action"},
        ]

        handle_voice_command(0, noise_floor=0.001)

        mock_get_items.assert_called_once_with("todo.shopping_list")
        mock_speak.assert_called_once_with(
            "Shopping List has 2 items: Apples, Bread."
        )

    @patch("command_handler.speak")
    @patch("command_handler.get_ha_todo_items", create=True)
    @patch("command_handler.parse_intent")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_todo_query_reports_empty_list(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_parse,
        mock_get_items, mock_speak,
    ):
        mock_fetch_devices.return_value = [
            {"entity_id": "todo.shopping_list", "name": "Shopping List"}
        ]
        mock_record.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.return_value = "what is on my shopping list"
        mock_parse.return_value = {
            "todo_items_entity_id": "todo.shopping_list",
            "todo_list_name": "Shopping List",
        }
        mock_get_items.return_value = []

        handle_voice_command(0, noise_floor=0.001)

        mock_speak.assert_called_once_with("Shopping List is empty.")

    @patch("command_handler.execute_ha_command")
    @patch("command_handler.parse_intent")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_scenario_successful_command_execution(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_parse, mock_exec
    ):
        """Scenario: Valid wake trigger leads to successful recording, transcription, parsing, and HA execution."""
        mock_fetch_devices.return_value = [{"entity_id": "switch.sonoff_s60zbtpg", "name": "Plug 1"}]
        mock_record.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.return_value = "turn off first plug"
        mock_parse.return_value = {
            "domain": "switch",
            "service": "turn_off",
            "entity_id": "switch.sonoff_s60zbtpg"
        }
        mock_exec.return_value = True
        mock_led = MagicMock()

        input_device = 0
        handle_voice_command(input_device, noise_floor=0.001, led=mock_led)
        
        mock_fetch_devices.assert_called_once()
        mock_record.assert_called_once()
        mock_transcribe.assert_called_once()
        mock_parse.assert_called_once()
        mock_exec.assert_called_once_with(
            "switch",
            "turn_off",
            "switch.sonoff_s60zbtpg",
            brightness_pct=None,
        )
        assert [call.args[0] for call in mock_led.set_state.call_args_list] == [
            AssistantState.LISTENING,
            AssistantState.PROCESSING,
            AssistantState.SUCCESS,
        ]

    @patch("command_handler.execute_ha_command")
    @patch("command_handler.parse_intent")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_failed_home_assistant_command_sets_failure_state(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_parse, mock_exec
    ):
        mock_fetch_devices.return_value = [{"entity_id": "switch.plug_1", "name": "Plug 1"}]
        mock_record.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.return_value = "turn on plug 1"
        mock_parse.return_value = {
            "domain": "switch",
            "service": "turn_on",
            "entity_id": "switch.plug_1",
        }
        mock_exec.return_value = False
        mock_led = MagicMock()

        handle_voice_command(0, noise_floor=0.001, led=mock_led)

        assert [call.args[0] for call in mock_led.set_state.call_args_list] == [
            AssistantState.LISTENING,
            AssistantState.PROCESSING,
            AssistantState.FAILURE,
        ]
        self.announce_problem.assert_called_once_with(
            "Hmm, I couldn't control that device. Please check Home Assistant."
        )

    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_recording_exception_logs_and_returns_with_failure_state(
        self, mock_fetch_devices, mock_record, mock_transcribe, caplog
    ):
        mock_fetch_devices.return_value = []
        mock_record.side_effect = RuntimeError("audio input failed")
        mock_led = MagicMock()

        handle_voice_command(0, noise_floor=0.001, led=mock_led)

        mock_transcribe.assert_not_called()
        assert "record_utterance failed" in caplog.text
        assert [call.args[0] for call in mock_led.set_state.call_args_list] == [
            AssistantState.LISTENING,
            AssistantState.FAILURE,
        ]

    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_device_fetch_exception_logs_and_returns_with_failure_state(
        self, mock_fetch_devices, mock_record, mock_transcribe, caplog
    ):
        mock_fetch_devices.side_effect = RuntimeError("device fetch failed")
        mock_record.return_value = np.zeros(16000, dtype=np.float32)
        mock_led = MagicMock()

        handle_voice_command(0, noise_floor=0.001, led=mock_led)

        mock_transcribe.assert_not_called()
        assert "fetch_ha_devices failed" in caplog.text
        assert [call.args[0] for call in mock_led.set_state.call_args_list] == [
            AssistantState.LISTENING,
            AssistantState.FAILURE,
        ]

    @patch("command_handler.parse_intent")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_device_fetch_failure_result_stops_before_transcription(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_parse,
        mock_failure_announcement,
    ):
        mock_fetch_devices.return_value = None

        def wait_until_cancelled(input_device, noise_floor, cancel_event):
            assert cancel_event.wait(timeout=1)
            return np.array([], dtype=np.float32)

        mock_record.side_effect = wait_until_cancelled
        mock_led = MagicMock()

        handle_voice_command(0, noise_floor=0.001, led=mock_led)

        mock_transcribe.assert_not_called()
        mock_parse.assert_not_called()
        assert [call.args[0] for call in mock_led.set_state.call_args_list] == [
            AssistantState.LISTENING,
            AssistantState.FAILURE,
        ]
        mock_failure_announcement.assert_called_once_with(
            "I couldn't access Home Assistant. Check its connection and access token."
        )

    @patch("command_handler.execute_ha_command")
    @patch("command_handler.parse_intent")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_slm_failure_announces_service_problem(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_parse,
        mock_exec, mock_failure_announcement,
    ):
        mock_fetch_devices.return_value = [{"entity_id": "switch.plug_1", "name": "Plug 1"}]
        mock_record.return_value = np.zeros(16000, dtype=np.float32)
        mock_transcribe.return_value = "turn on plug 1"
        mock_parse.return_value = None
        mock_led = MagicMock()

        handle_voice_command(0, noise_floor=0.001, led=mock_led)

        mock_exec.assert_not_called()
        mock_failure_announcement.assert_called_once_with(
            "Sorry, I couldn't parse the command."
        )
        assert mock_led.set_state.call_args_list[-1].args[0] == AssistantState.FAILURE

    @patch("command_handler.execute_ha_command")
    @patch("command_handler.transcribe_audio")
    @patch("command_handler.record_utterance")
    @patch("command_handler.fetch_ha_devices")
    def test_scenario_empty_audio_handling(
        self, mock_fetch_devices, mock_record, mock_transcribe, mock_exec
    ):
        """Scenario: User triggers wake word but records zero audio; workflow aborts safely."""
        mock_fetch_devices.return_value = []
        mock_record.return_value = np.array([], dtype=np.float32)
        mock_led = MagicMock()

        input_device = 0
        handle_voice_command(0, noise_floor=0.001, led=mock_led)
        
        mock_transcribe.assert_not_called()
        mock_exec.assert_not_called()
        assert [call.args[0] for call in mock_led.set_state.call_args_list] == [
            AssistantState.LISTENING,
            AssistantState.FAILURE,
        ]

class TestMusicAssistantMediaSearch:
    @pytest.fixture(autouse=True)
    def patches(self, monkeypatch):
        self.speak = MagicMock()
        self.search = MagicMock(return_value={
            "artists": [{"uri": "spotify://artist/1", "name": "AC/DC"}],
            "playlists": [{
                "uri": "spotify://playlist/1",
                "name": "AC/DC Greatest Hits",
            }],
            "tracks": [],
            "albums": [],
        })
        self.play = MagicMock(return_value=True)
        self.announce = MagicMock()
        self.conversation = MagicMock()
        monkeypatch.setattr("command_handler.speak", self.speak)
        monkeypatch.setattr("command_handler.search_music_assistant", self.search)
        monkeypatch.setattr("command_handler.play_music_assistant_media", self.play)
        monkeypatch.setattr("command_handler.process_ha_conversation", self.conversation)
        monkeypatch.setattr("command_handler._announce_problem", self.announce)
        monkeypatch.setattr("command_handler.record_utterance", lambda *a, **k: np.zeros(16000, dtype=np.float32))
        monkeypatch.setattr("command_handler.transcribe_audio", lambda *a, **k: "play ACDC on Sonos")
        monkeypatch.setattr("command_handler.fetch_ha_devices", lambda: [
            {
                "entity_id": "media_player.kitchen_kitchen",
                "name": "Sonos",
                "platform": "sonos",
                "config_entry_id": "sonos-entry",
            },
            {
                "entity_id": "media_player.kitchen_sonos",
                "name": "Sonos",
                "platform": "music_assistant",
                "config_entry_id": "music-assistant-entry",
            },
        ])
        monkeypatch.setattr("command_handler.parse_intent", lambda *a: {
            "conversation_text": "play ACDC on Sonos",
            "media_search_query": "ACDC",
            "media_player_name": "Sonos",
        })

    def test_searches_and_plays_playlist_on_music_assistant_entity(self, monkeypatch):
        handle_voice_command(0, noise_floor=0.001)

        self.search.assert_called_once_with("ACDC", "music-assistant-entry")
        self.play.assert_called_once_with(
            "media_player.kitchen_sonos", "spotify://playlist/1", "playlist"
        )
        self.speak.assert_called_once_with(
            "Playing AC/DC Greatest Hits on Sonos."
        )
        self.conversation.assert_not_called()

    def test_playback_failure_is_announced(self, monkeypatch):
        self.play.return_value = False

        handle_voice_command(0, noise_floor=0.001)

        self.announce.assert_called_once_with("Sorry, I couldn't start playback.")

    def test_playback_timeout_is_reported_as_pending_not_failure(self):
        self.play.return_value = None

        handle_voice_command(0, noise_floor=0.001)

        self.announce.assert_not_called()
        self.speak.assert_called_once_with(
            "I sent AC/DC Greatest Hits to Sonos. Music Assistant is "
            "taking longer than usual to start playback."
        )

    def test_explicit_album_search_plays_album_not_track(self, monkeypatch):
        monkeypatch.setattr("command_handler.parse_intent", lambda *a: {
            "conversation_text": "play the album with you here on Sonos",
            "media_search_query": "with you here",
            "media_search_type": "album",
            "media_player_name": "Sonos",
        })
        self.search.return_value = {
            "tracks": [{"uri": "wrong-track", "name": "Here Without You"}],
            "albums": [{"uri": "album-uri", "name": "With You Here"}],
        }

        handle_voice_command(0, noise_floor=0.001)

        self.search.assert_called_once_with("with you here", "music-assistant-entry", "album")
        self.play.assert_called_once_with("media_player.kitchen_sonos", "album-uri", "album")
        self.speak.assert_called_once_with("Playing With You Here on Sonos.")

    def test_explicit_album_search_does_not_fall_back_to_track(self, monkeypatch):
        monkeypatch.setattr("command_handler.parse_intent", lambda *a: {
            "conversation_text": "play the album with you here on Sonos",
            "media_search_query": "with you here",
            "media_search_type": "album",
            "media_player_name": "Sonos",
        })
        self.search.return_value = {
            "tracks": [{"uri": "wrong-track", "name": "Here Without You"}],
            "albums": [],
        }

        handle_voice_command(0, noise_floor=0.001)

        self.play.assert_not_called()
        self.announce.assert_called_once_with(
            "I couldn't find the album with you here in Music Assistant."
        )

    def test_explicit_artist_uses_returned_artist_and_playlist(self):
        from command_handler import _select_music_assistant_result

        results = {
            "artists": [{"uri": "artist-uri", "name": "AC/DC"}],
            "playlists": [{"uri": "playlist-uri", "name": "AC/DC Greatest Hits"}],
        }
        item, media_type = _select_music_assistant_result(results, "ACDC", "artist")
        assert (item["uri"], media_type) == ("playlist-uri", "playlist")

    def test_artist_query_with_punctuation_selects_matching_artist_playlist(self):
        from command_handler import _select_music_assistant_result

        results = {
            "artists": [{"uri": "artist-uri", "name": "AC/DC"}],
            "tracks": [{"uri": "track-uri", "name": "Enter Sandman"}],
            "playlists": [
                {"uri": "unrelated-uri", "name": "Guns n roses, acdc, Metallica"},
                {"uri": "artist-playlist-uri", "name": "AC/DC Greatest Hits"},
            ],
        }

        item, media_type = _select_music_assistant_result(results, "ACDC")

        assert item["uri"] == "artist-playlist-uri"
        assert media_type == "playlist"

    def test_artist_query_does_not_fall_back_to_unrelated_playlist(self):
        from command_handler import _select_music_assistant_result
        from ha_client import MusicAssistantError

        with pytest.raises(MusicAssistantError, match="couldn't find a playlist"):
            _select_music_assistant_result(
                {
                    "artists": [{"uri": "artist-uri", "name": "AC/DC"}],
                    "tracks": [{"uri": "track-uri", "name": "Enter Sandman"}],
                    "playlists": [{"uri": "playlist-uri", "name": "Classic Rock Hits"}],
                },
                "ACDC",
            )
