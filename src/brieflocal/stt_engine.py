"""Offline INT8 Whisper speech-to-text via faster-whisper (CTranslate2)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_STT_LOCK = threading.Lock()

STT_MODELS: dict[str, dict[str, str]] = {
    "tiny.en": {"label": "Whisper Tiny.en (INT8, fastest)", "dir_name": "whisper-tiny.en", "hf_size": "tiny.en"},
    "base.en": {"label": "Whisper Base.en (INT8, more accurate)", "dir_name": "whisper-base.en", "hf_size": "base.en"},
    "small.en": {"label": "Whisper Small.en (INT8, best quality)", "dir_name": "whisper-small.en", "hf_size": "small.en"},
}


@dataclass
class TranscriptSegment:
    start_sec: float
    end_sec: float
    text: str


@dataclass
class TranscriptionResult:
    text: str
    formatted_transcript: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    model_label: str = ""
    backend: str = "faster-whisper-int8"
    audio_duration_sec: float = 0.0
    latency_sec: float = 0.0
    rtfx: float = 0.0
    word_count: int = 0


def _mmss(sec: float) -> str:
    s = int(sec)
    return f"{s // 60:02d}:{s % 60:02d}"


def load_wav_array(path: Path) -> Any:
    """Decode a 16-bit PCM WAV to float32 mono 16 kHz without PyAV (avoids av/faster-whisper ABI drift)."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM WAV; convert with normalize_audio_file().")
        rate, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if rate != 16000 and len(data):
        idx = np.linspace(0, len(data) - 1, int(len(data) * 16000 / rate))
        data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
    return data


def download_model(model_id: str, models_dir: Path) -> Path:
    """One-time download of INT8-ready Whisper weights (needs network); later runs are offline."""
    from faster_whisper.utils import download_model as _dl

    target = models_dir / STT_MODELS[model_id]["dir_name"]
    target.mkdir(parents=True, exist_ok=True)
    _dl(STT_MODELS[model_id]["hf_size"], output_dir=str(target))
    return target


class LocalSTTEngine:
    def __init__(self, models_dir: Path | None = None, cpu_threads: int = 4) -> None:
        root = Path(__file__).resolve().parents[2]
        self.models_dir = Path(models_dir) if models_dir else root / "models"
        self.cpu_threads = cpu_threads
        self._model: Any = None
        self._model_id: str | None = None

    def available_local_models(self) -> list[str]:
        return [m for m, meta in STT_MODELS.items() if (self.models_dir / meta["dir_name"] / "model.bin").exists()]

    def _ensure_loaded_locked(self, model_id: str) -> Any:
        if model_id not in STT_MODELS:
            raise ValueError(f"Unknown STT model: {model_id}")
        if self._model is not None and self._model_id == model_id:
            return self._model
        local_dir = self.models_dir / STT_MODELS[model_id]["dir_name"]
        if not (local_dir / "model.bin").exists():
            raise FileNotFoundError(
                f"Whisper '{model_id}' is not cached at {local_dir}. "
                f"Run once with network: python -c \"from brieflocal.stt_engine import *; "
                f"download_model('{model_id}', Path('models'))\""
            )
        from faster_whisper import WhisperModel

        self._model = None
        self._model = WhisperModel(
            str(local_dir), device="cpu", compute_type="int8",
            cpu_threads=self.cpu_threads, num_workers=1, local_files_only=True,
        )
        self._model_id = model_id
        return self._model

    def transcribe_file(self, audio_path: Path | str, model_id: str = "tiny.en",
                        include_timestamps: bool = True, vad_filter: bool = True) -> TranscriptionResult:
        path = Path(audio_path)
        if not path.exists() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Audio file missing or empty: {path}")
        with _STT_LOCK:
            model = self._ensure_loaded_locked(model_id)
            t0 = time.perf_counter()
            audio = load_wav_array(path) if path.suffix.lower() == ".wav" else str(path)
            gen, info = model.transcribe(
                audio, beam_size=2, language="en", vad_filter=vad_filter,
                vad_parameters={"min_silence_duration_ms": 400},
                condition_on_previous_text=False,
            )
            segs = [TranscriptSegment(float(s.start), float(s.end), s.text.strip()) for s in gen if s.text.strip()]
            latency = max(0.001, time.perf_counter() - t0)
        dur = round(float(getattr(info, "duration", 0.0) or 0.0), 2)
        text = " ".join(s.text for s in segs).strip()
        formatted = (
            "\n".join(f"[{_mmss(s.start_sec)}] {s.text}" for s in segs) if include_timestamps else text
        )
        return TranscriptionResult(
            text=text, formatted_transcript=formatted, segments=segs,
            model_label=STT_MODELS[model_id]["label"], audio_duration_sec=dur,
            latency_sec=round(latency, 2), rtfx=round(dur / latency, 1) if dur else 0.0,
            word_count=len(text.split()),
        )
