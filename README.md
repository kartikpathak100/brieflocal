# BriefLocal — 100% Offline Voice-to-Brief & Cross-Meeting Memory

**BriefLocal** is a **100% free, open-source, paywall-free** local meeting studio built with **Python**, **Swift (`AVFoundation`)**, **INT8 `faster-whisper` (CTranslate2 + Silero VAD)**, **4-bit/8-bit Apple MLX (`Qwen2.5-0.5B-Instruct`)**, **SQLite FTS5**, and **Flet (Flutter)**.

Record meetings locally on your Mac, transcribe speech completely offline, distill structured summaries/actions/risks with a quantized on-device LLM, export Obsidian-ready Markdown, query across months of past meetings offline, and expose your meeting memory to Claude Desktop or Cursor via a local MCP server.

---

## Dual-Quantized On-Device Pipeline

```mermaid
flowchart LR
    A["Mac Mic / Audio File<br/>(Swift AVAudioRecorder · 16kHz WAV)"] --> B["INT8 Whisper STT<br/>(faster-whisper + Silero VAD · 19x RT)"]
    B --> C["4-bit / 8-bit Qwen2.5-0.5B<br/>(Apple MLX Metal · 138-166 tok/s)"]
    C --> D["Schema Extraction & Briefs<br/>(Summary, Decisions, Actions, Risks)"]
    D --> E["SQLite FTS5 Memory<br/>(Cross-Meeting RAG Q&A)"]
    D --> F["Obsidian .md Vault &<br/>Local MCP Server (stdio)"]
```

---

## Real Apple Silicon M2 Benchmarks

Measured directly on a MacBook Air M2 (16GB Unified Memory, `mlx==0.32.5`, `mlx-lm==0.32.2`, `faster-whisper==1.2.1`):

### 1. Local LLM Quantization (`Qwen/Qwen2.5-0.5B-Instruct`, `group_size=64`)

| Variant | Precision | Disk Size (MB) | Compression | Peak Metal RAM (MB) | Speed (tok/s) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original BF16/FP16 | 16-bit | 953.3 | 1.00x | 1071.7 | 71.4 | 1.00x |
| MLX 8-bit (`q8`) | 8-bit | 511.7 | 1.86x | 651.5 | 114.1 | 1.60x |
| MLX 4-bit (`q4`) | 4-bit | 276.1 | 3.45x | 416.6 | 137.9 | 1.93x |

*(During interactive Studio runs, 4-bit MLX reaches **~165–167 tok/s**.)*

### 2. Local Speech-to-Text (`faster-whisper` INT8 + Silero ONNX VAD)
- **Model:** `whisper-tiny.en` (`INT8`, ~39 MB)
- **Measured on 27.6s spoken 16kHz WAV:** `1.45s` transcription latency (**19.0x real-time**)

---

## Key Features (100% Unlocked, Zero Paywall)

1. **Native CoreAudio Voice Studio:** Zero-Homebrew Swift `AVAudioRecorder` capture (`mic_recorder.swift`) with live `MM:SS` timer, real-time dB audio meter, `.wav`/`.m4a`/`.mp3` import via macOS `afconvert`, and 1-click local spoken sample generation (`say`).
2. **6 Unlocked Distillation Workflows:** `Minutes`, `Risk Radar`, `Exec Recap`, `Action Items`, `Follow-Up Email`, and `Tone Polisher` — all calibrated for noisy ASR speech transcripts.
3. **Cross-Meeting Memory (Offline RAG):** Indexes every saved transcript and brief in SQLite FTS5 (`~/.brieflocal/memory.db`) so you can ask *"What did Acme promise last month?"* and get cited answers offline.
4. **Schema-Enforced Extraction + Obsidian Vault Export:** Extracts `summary`, `decisions`, `action_items`, `risks`, and `quotes`, and writes clean YAML-frontmatter `.md` files straight to `~/BriefLocal Vault`.
5. **Per-Device Hardware Auto-Tuner & Extensible Model Hub:** Profiles RAM (`8 GB` / `16 GB` / `24+ GB`), CPU cores, and battery/AC state (`sysctl` + `pmset` / `/proc/meminfo`) to auto-pick optimal models, plus a **Local Model Hub** (`src/brieflocal/model_registry.py`) to download/quantize `Qwen2.5-0.5B/1.5B/3B`, `Llama-3.2-1B`, `Gemma-2-2B`, or any custom Hugging Face repo—alongside a 3-tier responsive Gemini UI across **Mobile (`<640px`)**, **Tablet (`640–1023px`)**, and **Desktop (`>=1024px`)**.
6. **Competitive Strategy & Go-To-Market:** See [STRATEGY.md](STRATEGY.md) for how BriefLocal competes against Otter.ai, Granola, MacWhisper, Meetily, and OpenWhispr.
7. **Read-Only Local MCP Server (`src/brieflocal/mcp_server.py`):** Exposes `search_meetings`, `list_action_items`, `get_meeting`, and `list_meetings` over JSON-RPC stdio:

```json
{
  "mcpServers": {
    "brieflocal": {
      "command": "/path/to/brieflocal/.venv/bin/python",
      "args": ["/path/to/brieflocal/src/brieflocal/mcp_server.py"]
    }
  }
}
```

---

## Quickstart (Apple Silicon macOS)

```bash
cd brieflocal
uv sync

# 1. Quantize Qwen2.5-0.5B locally to 4-bit & 8-bit MLX (one-time)
uv run python src/brieflocal/quantize.py

# 2. Cache local INT8 Whisper tiny.en weights (one-time)
uv run python -c "from pathlib import Path; from brieflocal.stt_engine import download_model; download_model('tiny.en', Path('models'))"

# 3. Run the full test suite
uv run pytest -v

# 4. Launch BriefLocal Studio (desktop or loopback web)
uv run flet run src/main.py
# or
uv run flet run --web src/main.py
```
