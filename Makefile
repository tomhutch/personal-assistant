# Load .env file if it exists
ifneq (,$(wildcard .env))
    include .env
    export
endif

.PHONY: test run debug binary deploy help

help:
	@echo "Available commands:"
	@echo "  make run     - Run the Home Assistant voice assistant (INFO level)"
	@echo "  make debug   - Run the voice assistant with DEBUG logging enabled"
	@echo "  make test    - Run the per-function test suite via pytest"
	@echo "  make binary  - Build the standalone Linux binary via Docker (bin/)"

# Run the voice assistant.
# Note: sudo is required to access the usb led.
run:
	sudo sh -c 'set -a; [ ! -f .env ] || . ./.env; set +a; exec env PYTHONPATH=src .venv/bin/python src/main.py'

debug:
	sudo sh -c 'set -a; [ ! -f .env ] || . ./.env; set +a; exec env LOG_LEVEL=DEBUG PYTHONUNBUFFERED=1 PYTHONPATH=src .venv/bin/python -u src/main.py'

test:
	python -m pytest -v

# Ensure the local bin directory exists
bin:
	mkdir -p bin

# Requires Docker. Output: bin/personal-assistant - copy it to the server's
# bin directory before running setup.sh there (see README, "Deploying on Ubuntu").
# The binary is platform-specific; for an ARM64 server use:
#   make binary PLATFORM=linux/arm64
PLATFORM ?= linux/amd64

binary:
	git submodule update --init --recursive
	docker build --platform $(PLATFORM) -f Dockerfile.builder -o ./bin .

# Build, copy to service path, and restart systemd
deploy:
	sudo -v
	$(MAKE) binary
	chmod +x ./bin/personal-assistant
	bash setup.sh
	systemctl --user restart personal-assistant
