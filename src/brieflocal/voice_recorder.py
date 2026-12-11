"""Local voice capture: native CoreAudio recorder, file import, and spoken sample generation."""

from __future__ import annotations

import os
import subprocess
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

NATIVE_DIR = Path(__file__).resolve().parent / "native"
SWIFT_SRC = NATIVE_DIR / "mic_recorder.swift"
RECORDER_BIN = NATIVE_DIR / "mic_recorder"
RECORDINGS_DIR = Path.home() / ".brieflocal" / "recordings"
AUDIO_EXTS = {".wav", ".m4a", ".mp3", ".aac", ".caf", ".flac", ".aiff"}

SAMPLE_MEETING_TEXT = (
    "Okay team, quick sync on the Q3 launch. Priya confirmed the auth service passed load tests "
    "at twelve thousand requests per second, so we are ready to deploy on Tuesday. "
    "Legal still needs the SOC2 addendum signed by Acme before Friday, and that is a blocker. "
    "Marcus wants to drop the legacy CSV importer from version one to save two weeks. "
    "Sarah will send the updated pricing page copy by tomorrow at three p.m."
)


class VoiceRecordingError(RuntimeError):
    """Raised for user-actionable recording problems."""


def ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def ensure_recorder_binary() -> Path:
    """Compile the Swift recorder with the system swiftc if needed."""
    if RECORDER_BIN.exists() and os.access(RECORDER_BIN, os.X_OK):
        return RECORDER_BIN
    if not SWIFT_SRC.exists():
        raise VoiceRecordingError("Recorder source missing.")
    swiftc = "/usr/bin/swiftc"
    if not Path(swiftc).exists():
        raise VoiceRecordingError("Xcode command line tools required: run `xcode-select --install`.")
    proc = subprocess.run(
        [swiftc, "-O", str(SWIFT_SRC), "-o", str(RECORDER_BIN)],
        capture_output=True, text=True, timeout=240,
    )
    if proc.returncode != 0:
        raise VoiceRecordingError(f"Could not compile recorder: {proc.stderr.strip()[:300]}")
    return RECORDER_BIN


def validate_wav_info(wav_path: Path) -> dict[str, float | int]:
    with wave.open(str(wav_path), "rb") as w:
        frames, rate = w.getnframes(), w.getframerate()
        return {
            "channels": w.getnchannels(),
            "sample_rate": rate,
            "duration_sec": round(frames / float(rate or 1), 2),
            "size_kb": round(wav_path.stat().st_size / 1024, 1),
        }


def normalize_audio_file(input_path: Path, output_path: Path | None = None) -> Path:
    """Convert any supported audio file to 16 kHz mono WAV using macOS afconvert."""
    input_path = Path(input_path).expanduser()
    if not input_path.exists():
        raise VoiceRecordingError(f"File not found: {input_path}")
    if input_path.suffix.lower() not in AUDIO_EXTS:
        raise VoiceRecordingError(f"Unsupported audio type: {input_path.suffix}")
    out = output_path or ensure_private_dir(RECORDINGS_DIR) / f"import-{datetime.now():%Y%m%d-%H%M%S}.wav"
    proc = subprocess.run(
        ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(input_path), str(out)],
        capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0 or not out.exists():
        raise VoiceRecordingError(f"Audio conversion failed: {proc.stderr.strip()[:200]}")
    try:
        os.chmod(out, 0o600)
    except OSError:
        pass
    return out


def synthesize_sample_meeting_wav(output_path: Path | None = None, text: str | None = None) -> Path:
    """Generate a spoken meeting WAV locally with macOS `say` (no mic needed)."""
    out = output_path or ensure_private_dir(RECORDINGS_DIR) / f"sample-{datetime.now():%Y%m%d-%H%M%S}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    aiff = out.with_suffix(".aiff")
    r1 = subprocess.run(["/usr/bin/say", "-o", str(aiff), text or SAMPLE_MEETING_TEXT],
                        capture_output=True, text=True, timeout=120)
    if r1.returncode != 0:
        raise VoiceRecordingError(f"`say` failed: {r1.stderr.strip()[:200]}")
    r2 = subprocess.run(["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(out)],
                        capture_output=True, text=True, timeout=120)
    aiff.unlink(missing_ok=True)
    if r2.returncode != 0:
        raise VoiceRecordingError(f"afconvert failed: {r2.stderr.strip()[:200]}")
    try:
        os.chmod(out, 0o600)
    except OSError:
        pass
    return out


class VoiceRecorder:
    """Start/stop microphone recording via the native recorder subprocess."""

    def __init__(self, recordings_dir: Path | None = None) -> None:
        self.recordings_dir = ensure_private_dir(recordings_dir or RECORDINGS_DIR)
        self._proc: subprocess.Popen[str] | None = None
        self._path: Path | None = None
        self._started = 0.0
        self.latest_level_db = -80.0
        self._reader: threading.Thread | None = None

    @property
    def is_recording(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._started if self.is_recording else 0.0

    def normalized_level(self) -> float:
        return max(0.0, min(1.0, (self.latest_level_db + 55.0) / 55.0))

    def _read_loop(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if line.startswith("LEVEL:"):
                try:
                    self.latest_level_db = float(line.split(":", 1)[1])
                except ValueError:
                    pass

    def start_recording(self, output_path: Path | None = None) -> Path:
        if self.is_recording:
            raise VoiceRecordingError("Already recording.")
        binary = ensure_recorder_binary()
        path = output_path or self.recordings_dir / f"meeting-{datetime.now():%Y%m%d-%H%M%S}.wav"
        proc = subprocess.Popen([str(binary), str(path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1)
        assert proc.stdout is not None
        ready = {"ok": False}

        def wait_ready() -> None:
            line = proc.stdout.readline()  # type: ignore[union-attr]
            ready["ok"] = line.strip() == "READY"

        t = threading.Thread(target=wait_ready, daemon=True)
        t.start()
        t.join(timeout=15)  # allows time for the macOS permission prompt
        if not ready["ok"]:
            err = ""
            try:
                proc.kill()
                err = (proc.stderr.read() if proc.stderr else "").strip()  # type: ignore[union-attr]
            except Exception:
                pass
            raise VoiceRecordingError(err.replace("ERROR: ", "") or "Microphone unavailable.")
        self._proc, self._path, self._started = proc, path, time.monotonic()
        self.latest_level_db = -80.0
        self._reader = threading.Thread(target=self._read_loop, args=(proc,), daemon=True)
        self._reader.start()
        return path

    def stop_recording(self) -> Path:
        if self._proc is None or self._path is None:
            raise VoiceRecordingError("Not recording.")
        proc, path = self._proc, self._path
        try:
            if proc.stdin:
                proc.stdin.write("\n")
                proc.stdin.flush()
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=3)
        self._proc = None
        if not path.exists() or path.stat().st_size <= 44:
            raise VoiceRecordingError("Recording was empty; check microphone permission.")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return path


def wipe_recordings(recordings_dir: Path | None = None) -> int:
    """Delete all stored audio files; returns count removed."""
    d = recordings_dir or RECORDINGS_DIR
    n = 0
    if d.exists():
        for f in d.iterdir():
            if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
                f.unlink(missing_ok=True)
                n += 1
    return n
