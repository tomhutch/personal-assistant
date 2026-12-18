# --- Stage 1: build the executable ---
FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the app's pinned dependencies and PyInstaller
COPY requirements.txt .
RUN pip install --no-cache-dir pyinstaller -r requirements.txt

# Install openWakeWord from GitHub with --no-deps to bypass the legacy tflite-runtime check
RUN pip install --no-cache-dir --no-deps "git+https://github.com/dscripka/openWakeWord.git@v0.6.0"

# Pre-download openWakeWord model weights inside the container
RUN python -c "import openwakeword.utils; openwakeword.utils.download_models()"

# Copy the application source
COPY . .

# Fail early with a clear message if the git submodule wasn't checked out
RUN test -d vendor/ohf-voice-intents/sentences/en \
    || (echo "vendor/ohf-voice-intents is empty: run git submodule update --init" >&2; exit 1)

# Bundle into a single executable, collecting all assets
RUN pyinstaller --onefile --name personal-assistant \
    --collect-all openwakeword --collect-all piper --collect-all speexdsp_ns \
    --collect-all libusb_package --collect-all aioesphomeapi --paths src \
    --add-data "src/intents/custom_intents.yaml:intents" \
    --add-data "sounds:sounds" \
    --add-data "vendor/ohf-voice-intents/sentences/en:vendor/ohf-voice-intents/sentences/en" \
    --add-data "vendor/ohf-voice-intents/rules/en:vendor/ohf-voice-intents/rules/en" \
    --add-data "vendor/ohf-voice-intents/lists/en:vendor/ohf-voice-intents/lists/en" \
    src/main.py

# --- Stage 2: export artifact ---
FROM scratch AS export
COPY --from=builder /app/dist/personal-assistant /personal-assistant