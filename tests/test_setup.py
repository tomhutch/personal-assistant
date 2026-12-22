import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_environment_setup(directory):
    script = (ROOT / "setup.sh").read_text()
    section = script.split('echo "=== 7. Preparing .env ==="', 1)[1].split(
        'echo "=== 8. Registering systemd services ==="', 1
    )[0]
    return subprocess.run(
        ["bash", "-eu", "-c", section],
        cwd=directory,
        capture_output=True,
        text=True,
    )


def test_setup_enables_speex_in_new_environment(tmp_path):
    (tmp_path / ".env.example").write_text((ROOT / ".env.example").read_text())

    result = run_environment_setup(tmp_path)

    assert result.returncode == 0, result.stderr
    env_file = tmp_path / ".env"
    assert "WAKE_WORD_ENABLE_SPEEX_NOISE_SUPPRESSION=true\n" in env_file.read_text()
    assert os.stat(env_file).st_mode & 0o777 == 0o600


def test_setup_preserves_existing_environment(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("WAKE_WORD_ENABLE_SPEEX_NOISE_SUPPRESSION=false\n")

    result = run_environment_setup(tmp_path)

    assert result.returncode == 0, result.stderr
    assert env_file.read_text() == "WAKE_WORD_ENABLE_SPEEX_NOISE_SUPPRESSION=false\n"


def test_setup_rejects_missing_speex_setting(tmp_path):
    (tmp_path / ".env.example").write_text("LOG_LEVEL=INFO\n")

    result = run_environment_setup(tmp_path)

    assert result.returncode != 0
    assert "expected Speex setting not found" in result.stderr
    assert not (tmp_path / ".env").exists()


def test_setup_checks_the_binary_used_by_systemd(tmp_path):
    script = (ROOT / "setup.sh").read_text()
    section = script.split('echo "=== 6. Checking the standalone app binary ==="', 1)[1].split(
        'echo "=== 7. Preparing .env ==="', 1
    )[0]
    env = os.environ.copy()
    env.update(APP_BIN="bin/personal-assistant", BASE_DIR=str(tmp_path), DEPLOY_USER="test")
    (tmp_path / "personal-assistant").write_text("stale binary")
    (tmp_path / "personal-assistant").chmod(0o755)
    result = subprocess.run(
        ["bash", "-eu", "-c", section], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "bin/personal-assistant" in result.stderr

    (tmp_path / "bin").mkdir()
    binary = tmp_path / "bin" / "personal-assistant"
    binary.write_text("new binary")
    result = subprocess.run(
        ["bash", "-eu", "-c", section], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert os.access(binary, os.X_OK)


def test_deploy_uses_build_output_path(tmp_path):
    (tmp_path / "Makefile").write_text((ROOT / "Makefile").read_text())
    result = subprocess.run(
        ["make", "-n", "deploy"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert "-o ./bin ." in result.stdout
    assert "chmod +x ./bin/personal-assistant" in result.stdout
    assert "dist/personal-assistant" not in result.stdout


def test_setup_uses_downloaded_whisper_model_in_service():
    script = (ROOT / "setup.sh").read_text()
    service = (ROOT / "systemd" / "whisper-server.service").read_text()

    assert 'WHISPER_MODEL="small.en"' in script
    assert 'download-ggml-model.sh "$WHISPER_MODEL"' in script
    assert 's|%%WHISPER_MODEL%%|${WHISPER_MODEL}|g' in script
    assert "models/ggml-%%WHISPER_MODEL%%.bin" in service
