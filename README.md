# Personal Assistant

A lightweight local voice controlled personal assistant that captures microphone input, transcribes via local `whisper-server`, parses intent using either an SLM (Qwen 2.5 0.5B) or deterministic Hassil intents, and controls Home Assistant devices (and other things).

---

## Quickstart Guide

### Prerequisites

```bash
# macOS
brew install cmake
# Ubuntu
sudo apt update && sudo apt install -y cmake build-essential git curl
```

### Install Python 3.12 (required for openwakeword)

macOS (via Homebrew):
```
brew install python@3.12
```

Ubuntu / Debian:
```
sudo apt update
sudo apt install software-properties-common -y
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev -y
```

### Set Up Virtual Environment
```bash
python3.12 -m venv .venv
source .venv/bin/activate
.venv/bin/pip install -r requirements.txt
```

### Install openwakeword

On OSX:
```
pip install openwakeword onnxruntime
```

On Ubuntu this requires downloading from source and downloading pretrained model weights:
```
.venv/bin/pip install git+https://github.com/dscripka/openWakeWord.git --no-deps
.venv/bin/python -c "import openwakeword.utils; openwakeword.utils.download_models()"
```

### Install Piper voice

Piper is installed with `requirements.txt`. Download the default medium-quality
US English voice from the repository root:
```bash
.venv/bin/python -m piper.download_voices en_US-norman-medium
```

Set `PIPER_VOICE_MODEL` to another downloaded `.onnx` path to use a different
voice. The Ubuntu `setup.sh` deployment downloads the default voice automatically.
Piper uses the system's default output device by default. To choose another
output, set `PIPER_OUTPUT_DEVICE` to a fragment of its device name; PulseAudio
devices are preferred when multiple matching entries are available.

### Wake-word detection

Set `WAKE_WORD_CONFIDENCE_THRESHOLD` to a value greater than `0` and at most `1`
(default `0.5`) to adjust wake-word sensitivity. Set `WAKE_WORD_VAD_THRESHOLD`
between `0` and `1` to enable Silero voice activity detection for wake-word
predictions; the default `0` disables it. A higher VAD threshold can reduce
non-speech false positives but may also miss speech.

Set `WAKE_WORD_ENABLE_SPEEX_NOISE_SUPPRESSION=true` to enable Speex noise
suppression for wake-word audio. It defaults to `false` in the app and example
environment file; the Linux `setup.sh` enables it in newly created service
environment files. Speex is supported on Linux x86 and ARM64, with the
`speexdsp-ns` package installed. Enabling it without the backend causes model
initialization to fail. These settings affect wake-word detection, not the
subsequent command recording.

### Command recording

After the wake word is detected, the assistant plays `sounds/listening.wav`.
The existing microphone stream buffers audio from around the wake word, including
speech during the cue, so there is no need to wait for a new recording stream.
The cue uses the same output-device selection as speech and timer sounds; the
microphone may also pick it up, which can affect speech detection or transcription.

After the wake word, Silero voice activity detection (VAD) determines when the
command contains speech. Recording stops after at least 1 second without detected
speech (checked per audio block), after three seconds if no speech is detected,
or after ten seconds of post-detection audio as a safety limit, plus up to
0.4 seconds of wake-word audio for context. Set `COMMAND_VAD_THRESHOLD` between `0` and `1`
(default `0.5`): higher values require stronger evidence of speech and may
miss quiet speech. Background voices or music can still be classified as speech.
This setting is independent of the wake-word VAD threshold.

Set `MIC_INPUT_GAIN` in the assistant's environment to adjust microphone input
level (default `1.0`, unchanged). For example, `MIC_INPUT_GAIN=1.5` raises the
app's input level; `0` mutes it. The value must be a non-negative finite number.
Gain is applied before local wake-word detection and command recording, as well
as to satellite microphone audio. Samples are clipped at full scale, so
excessive gain can distort audio; this does not change the USB microphone's
hardware gain or affect other applications.

Set `COMMAND_VAD_THRESHOLD=0` to use the previous energy-based detection
instead. The minimum RMS threshold defaults to `0.003` on normalized microphone samples.
Set `COMMAND_MIN_SPEECH_RMS` in the assistant's environment to a positive number
to adjust it: increase it if quiet background noise keeps recording open, or
decrease it if speech is being missed. The effective threshold is the higher of
this setting and 1.8 times the supplied noise floor. The wake-word path currently
supplies a fixed baseline of `0.001` rather than measuring the room's noise
level. This is an energy threshold, not speech recognition: music louder than
the threshold can keep recording open until the safety limit, and raising it
too far can miss quiet speech.

### ESPHome voice satellites

The assistant can connect directly to a `techo5-dot` Echo Dot over its encrypted
ESPHome native API. Wake-word detection stays on the Dot; the server receives
16 kHz mono PCM, detects the end of speech, uses Whisper and the existing
command handlers, and sends Piper audio back to that Dot. An HA Assist pipeline
is not required. The local microphone loop remains enabled unless explicitly
disabled.

1. Make sure the Dot's wake word is enabled in its ESPHome configuration and
   note its network address and ESPHome API encryption key. Keep the key private.
   The assistant host must be able to reach the Dot on TCP port 6053 (or the
   configured alternative).
2. The Dot permits only one voice subscriber. In Home Assistant, open the Dot's
   ESPHome device, open its **Assist satellite** entity's settings, and disable
   that entity. Reload the ESPHome integration if necessary to release the
   subscription; leave the device and its media player and other entities
   enabled. The exact UI labels may vary by HA version. If a previous client
   retains the subscription, reconnect the Dot and restart the assistant.
3. Add a JSON array to the server's private `.env`, using the actual address and
   key. Single-quote the complete JSON value as shown, not the individual JSON
   strings. Restrict access to `.env` and never commit or share the key:

   ```dotenv
   SATELLITES='[{"id":"kitchen","host":"192.168.1.50","noise_psk":"REPLACE_WITH_DEVICE_API_KEY","area":"Kitchen","media_player_entity_id":"media_player.kitchen"}]'
   # Optional: run without a local microphone/speakerphone.
   LOCAL_AUDIO_ENABLED=false
   ```

   `id`, `host` and `noise_psk` are required; IDs must be unique. `port`
   defaults to `6053`. `area` and `media_player_entity_id` are optional; the
   latter must be a discovered Music Assistant player entity. Add more objects
   to the array for more Dots. Restart `python-app` after editing its systemd
   environment file, or restart the app when running manually.
4. Check `journalctl -u python-app -f` (or the app's console output), then say
   the configured wake word and a short command. A log saying the subscription
   was **requested** confirms a connection, not that the Dot accepted the
   subscription. If nothing happens, check the key, network, wake-word setting,
   and competing HA subscriber. Do not post the API key with diagnostic logs.
   The ESPHome library's debug-level protocol and raw audio/frame dumps are
   suppressed even with `make debug`; warnings and errors remain visible.
   Other logs, including transcripts when enabled, can still contain sensitive
   information.

Each satellite has its own timer namespace and replies are sent to its own
connection. Named Music Assistant speakers take precedence over the configured
default; the default is used for supported unnamed music commands. An area
prefers matching devices for local intent matching, but is not forwarded to HA
conversation delegation, so it does not guarantee room targeting for delegated
commands. Timers are in memory; their native Dot alarm delivery and dismissal
depend on firmware support and have not yet been verified on `dot-v1.0.106`.
An alarm cannot be delivered while its Dot is disconnected. Satellite
recordings and concurrent turns are bounded; a timed-out server-side operation
may still finish in the background and an already-issued action cannot be undone.

### Timer alarms

When a local timer finishes, its chime repeats for up to 60 seconds. To silence
it sooner, say "Hey Jarvis, stop" (also supported: "stop it", "stop the timer",
"stop timer", "dismiss", or "silence"). The assistant must detect the wake word
and transcribe the command; saying "stop" without the wake word is not supported.
The current command pipeline also requires Home Assistant device discovery to
succeed, even though stopping the alarm itself is local. Chiming may make the
wake word or command harder to hear.

### Start the Llama Server (Qwen 2.5 0.5B SLM, port 8080)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build llama.cpp/build --config Release --target llama-server --parallel

mkdir -p models
curl -L --fail -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

./llama.cpp/build/bin/llama-server \
  -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --port 8080 --ctx-size 2048 \
  -fa on --cache-prompt --cache-reuse 256 \
  --host 127.0.0.1
```

### Start the Whisper Server (port 8081)

In a second terminal:

```bash
git clone https://github.com/ggml-org/whisper.cpp.git
cmake -S whisper.cpp -B whisper.cpp/build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-O3 -march=native" \
  -DCMAKE_CXX_FLAGS="-O3 -march=native"
cmake --build whisper.cpp/build --config Release --target whisper-server --parallel 4
(cd whisper.cpp && bash ./models/download-ggml-model.sh tiny.en)

./whisper.cpp/build/bin/whisper-server \
  -m whisper.cpp/models/ggml-tiny.en.bin \
  -t 4 \
  --port 8081 --host 127.0.0.1
```

### Setup USB LED

On MacOS:
```
brew install libusb
```

On linux:
```
sudo apt-get install libusb-1.0-0 libusb-1.0-0-dev
```

Set `LED_ENABLED=false` if no USB LED device is available.

Manually test different states with:
```
PYTHONPATH=src .venv/bin/python led_manual_test.py success
```

### Test

Initialize the pinned OHF-Voice sentence corpus once after cloning:

```bash
git submodule update --init --recursive
```

The deterministic intent parser uses the English HassIL templates from
`vendor/ohf-voice-intents`. Add project-specific templates in
`src/intents/custom_intents.yaml`; its `intents`, `expansion_rules`, and `lists`
sections are merged on top of the upstream data.

```bash
make test
```

### Run

With both servers running:

```
make run
```

The app finds the servers via `WHISPER_URL` (default `http://localhost:8081/inference`) and
`SLM_URL` (default `http://localhost:8080/v1/chat/completions`), so no extra configuration
is needed.

---

## Deploying on Ubuntu (bare metal)

The production deployment runs the whole stack under **systemd**: two model servers
(`llama-server` on port 8080, `whisper-server` on port 8081) and the Python app itself,
packaged as a **standalone binary** via PyInstaller — the server needs no Python, pip,
or virtualenv. `setup.sh` automates server-side installation; the `systemd/` directory
holds the three unit files.

### 1. Build the standalone binary (dev machine)

With Docker Desktop running, from the repo root:

```bash
make binary
# or, explicitly:
docker build --platform linux/amd64 -f Dockerfile.builder -o ./bin .
```

This produces `bin/personal-assistant`, a self-contained Linux executable (the
interpreter and all dependencies are embedded). The binary is platform-specific —
build it for the server's architecture. For an ARM64 server (e.g. AWS Graviton):

```bash
make binary PLATFORM=linux/arm64
```

### 2. Deploy on Linux server

```bash
cd ~
git clone https://github.com/tomhutch/personal-assistant.git
cd personal-assistant
make deploy
```

`make deploy` prompts for sudo authentication before building. You may be
prompted again if the sudo authentication cache expires during deployment.

`setup.sh` installs system dependencies, downloads the Qwen 2.5 0.5B GGUF,
configures and incrementally rebuilds CPU-enabled `llama-server` into
`/usr/local/bin` and CPU-enabled `whisper.cpp`. It then verifies the app binary,
generates `.env` from `.env.example`, and registers and starts the three systemd
services. It downloads and runs Whisper `tiny.en`.
A newly generated `.env` enables Speex noise suppression; an existing
`.env` is left untouched, so set `WAKE_WORD_ENABLE_SPEEX_NOISE_SUPPRESSION=true`
there manually if desired. Rebuild and deploy the standalone binary to include
the Speex backend before enabling it. The llama-server unit uses `--load-mode mmap+mlock` to keep model pages
resident in RAM and sets an unlimited memlock limit; ensure the host has enough
available memory for the model and context.

The user service runs `bin/personal-assistant`. Rebuild and deploy this binary
after changes to the code or bundled sounds; pulling the repository alone does
not update a previously built executable. If the listening cue is missing, check
`journalctl --user -u personal-assistant` for `Could not play listening sound`
and verify the selected output device.

> After the first run, edit `/home/ubuntu/personal-assistant/.env` and set your
> `HA_TOKEN`, then `sudo systemctl restart python-app`.

### Configuration (`.env`)

The app reads all endpoints from environment variables (see `config.py`), injected by
systemd via `EnvironmentFile=/home/ubuntu/personal-assistant/.env`:

| Variable      | Default                          | Description                              |
| ------------- | -------------------------------- | ---------------------------------------- |
| `WHISPER_URL` | `http://localhost:8081/inference`| Full Whisper inference endpoint          |
| `SLM_URL`     | `http://localhost:8080/v1/chat/completions` | Full Qwen SLM endpoint (the instructions' `LLAMA_URL`) |
| `HA_URL`      | `http://localhost:8123`          | Home Assistant base URL                  |
| `HA_TOKEN`    | *(empty)*                        | Home Assistant long-lived access token   |
| `LOG_LEVEL`   | `INFO`                           | Logging level (the instructions' `DEBUG` flag) |
| `LOG_TRANSCRIPTS` | `true`                       | Log recognized command transcripts at INFO level |

Transcripts can contain sensitive speech and will be stored wherever the
assistant's logs are collected (for example, the systemd journal). Set
`LOG_TRANSCRIPTS=false` to disable the explicit transcript log. This is not a
privacy guarantee: other logs may contain parts of commands or responses, and
Whisper, Home Assistant, and the optional SLM have their own logging settings.
`LOG_LEVEL=WARNING` or higher also suppresses the INFO transcript log.

### Playing music

For named pause, stop, resume, next, previous, mute and volume commands, the assistant controls a
uniquely matching Music Assistant player directly, preferring it over any
same-named entity from another integration. If there is no unique match, or no
speaker is named, the command goes to Home Assistant's conversation service.
For example, "pause Sonos" and "stop Sonos" both pause playback, which can
then be resumed. Successful direct controls are silent; failures are announced.
For example, "set Sonos volume to 30 percent" (or "Sonos volume to 30 percent"),
"mute Sonos" and "turn up Sonos
volume" target the Music Assistant player. A relative change by a specific
percentage remains delegated to Home Assistant.
For "play X on Sonos", the assistant
searches the configured Music Assistant provider through Home Assistant, then
plays the selected result on the Music Assistant media-player entity. Exact
artist requests select the best matching playlist; track, album, and playlist
queries play their matching result. Link Spotify as a provider in Music
Assistant. No Spotify developer credentials are needed in this app's `.env`.
If Home Assistant exposes the same speaker through multiple integrations, the
assistant selects the entity registered by Music Assistant for search playback.
To search a specific type, say for example "play the album Back in Black on
Sonos", "play the song Thunderstruck on Sonos", or "play the playlist Classic
Rock on Sonos". Explicit artist searches still play a matching artist playlist.
Without a type, track results are preferred unless the query matches an artist.
Results are ranked by the provider and can be approximate; if no result of the
requested type is found, the assistant does not fall back to another type.

### Managing the stack

On Ctrl+C or SIGTERM, the assistant attempts a graceful shutdown. If cleanup
is still blocked after 10 seconds, it logs a timeout and exits forcibly with a
nonzero status.

```bash
systemctl status python-app llama-server whisper-server   # status of all three
sudo journalctl -u python-app -f                          # follow logs (swap the unit name)
sudo systemctl restart llama-server whisper-server python-app  # restart everything
sudo systemctl stop python-app                            # stop the app (servers keep running)
```

All three units use `Restart=always` with a 5 s backoff, and `WantedBy=multi-user.target`
so the whole stack comes back automatically on boot. Note that `python-app` needs a
microphone attached to the host, and the `ubuntu` user is added to the `audio` group by
`setup.sh` for device access.
