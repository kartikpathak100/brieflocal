# Privacy Policy — BriefLocal

**Effective Date:** December 11, 2026  
**Developer:** Kartik Pathak (Ascent)

## 1. 100% On-Device Audio & Text Processing
BriefLocal records microphone audio natively via macOS CoreAudio (`AVFoundation`), transcribes it locally with INT8 `faster-whisper`, and distills summaries/Q&A locally using quantized Apple MLX `Qwen2.5-0.5B-Instruct`. **Zero bytes of your audio, transcripts, or meeting memory are sent to any BriefLocal server or third-party cloud AI API.**

## 2. One-Time Setup Downloads
Downloading initial model weights (`Qwen/Qwen2.5-0.5B-Instruct` and `whisper-tiny.en`) from Hugging Face happens once during setup. At runtime, BriefLocal sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, loads Whisper with `local_files_only=True`, and launches Flet web mode bound to `127.0.0.1` with `no_cdn=True`.

## 3. Local Storage, Audio Hygiene & Deletion
- Recordings are saved under `~/.brieflocal/recordings/` (`0700` dir / `0600` files) and are **automatically deleted right after transcription** when *"Delete raw audio after transcription"* is enabled (on by default).
- Meeting memory (`~/.brieflocal/memory.db`) and preferences (`~/.brieflocal/brieflocal.db`) use `0600` user-only permissions. Enable **macOS FileVault** for full-disk encryption at rest.
- You can wipe all recordings or wipe all meeting memory in one click under **Settings**.
