# Changelog

## [v0.2.0] — Qwen 2.5 7B QLoRA, 2-Pass Grounded Pipeline & Model Hub
- **2-Pass Turn-Chunked Summarizer (`pipeline.py`):** Overlapping turn segmentation preserving multi-word `Name:` speaker labels, low-temp JSON Pass-1 extraction, Jaccard deduplication, deterministic owner/deadline/claim grounding (`_HOUSEKEEPING_ACTION_RE`, `:00` time normalization, spoken number-word matching), and `_sanitize_tldr` preventing duplicate Markdown sections and raw Python dict leaks.
- **20-Subagent Dataset & Two-Round QLoRA Pipeline (`trainer.py`, `eval_harness.py`, `publish_hf.py`):** 30 domain-specific scenarios + 2 gold benchmark transcripts → 64 `v1` + 68 `v2` hard-negative chat examples, Colab A100/L4/T4 notebook (`notebooks/brieflocal_colab_finetune.ipynb`), and Hugging Face Hub uploader.
- **Google Colab A100 Training Results:** `Qwen/Qwen2.5-7B-Instruct` Round 1 (`train_loss 2.2756`, `eval_loss 2.0230`, `59.50%` token acc) → Round 2 (`train_loss 1.8485`, `eval_loss 1.7924`, `63.29%` token acc), published as [`v0.2.0` GitHub Release](https://github.com/kartikpathak100/brieflocal/releases/tag/v0.2.0).
- **Context & Token Limits:** Output cap raised up to `4096` tokens (`1536` default), `MAX_INPUT_CHARS=24000`, and `max_chars_per_chunk=4800`.
- **94 Automated Tests:** Verified across edge cases, 2-pass grounding, QLoRA dataset/eval/HF card, hardware auto-tuner, storage, UI, MLX GPU, and INT8 Whisper STT.

## [v0.1.0] — Initial Dual-Quantized Apple Silicon Studio
- Native Swift `AVAudioRecorder` CoreAudio capture (`mic_recorder.swift`) + INT8 `faster-whisper` with Silero VAD (`19.0×` real-time).
- 4-bit / 8-bit Apple MLX quantization & M2 benchmarks (`137.9–167 tok/s`, `416.6 MB` peak RAM).
- Cross-meeting SQLite FTS5 RAG (`memory.py`), Obsidian vault export (`vault.py`), and read-only stdio MCP server (`mcp_server.py`).
- Gemini-inspired 3-tier responsive dark UI (`ui.py`) and zero paywall.
