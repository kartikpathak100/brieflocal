<div align="center">

# BriefLocal

**Your meetings, quantized and searchable on-device — zero cloud, zero Ollama setup, zero paywall.**

Native CoreAudio Voice Capture · INT8 Faster-Whisper (`19.0×` RT) · 4-bit/8-bit Apple MLX (`138–167 tok/s`) · Offline Cross-Meeting RAG · MCP Server

<p>
  <img src="https://img.shields.io/badge/License-Apache--2.0-6366F1?style=for-the-badge" alt="Apache-2.0 License" />
  <img src="https://img.shields.io/badge/Apple_Silicon-MLX_4--bit%20%2F%208--bit-34D399?style=for-the-badge&logo=apple&logoColor=white" alt="Apple Silicon MLX" />
  <img src="https://img.shields.io/badge/Whisper_STT-INT8_CTranslate2-38D5F2?style=for-the-badge" alt="INT8 Whisper" />
  <img src="https://img.shields.io/badge/Tests-94_Passed-81C995?style=for-the-badge" alt="94 Tests Passed" />
  <img src="https://img.shields.io/badge/MCP-Ready-9B72CB?style=for-the-badge" alt="MCP Server" />
</p>

<p>
  <a href="#why-brieflocal">Why BriefLocal</a> ·
  <a href="#benchmarks">Real M2 Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#model-hub--device-tuning">Model Hub</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="STRATEGY.md">Competitive Strategy</a>
</p>

<br />

<img src="docs/preview-studio.png" alt="BriefLocal Gemini-inspired Dark Studio UI" width="860" />

</div>

---

## Why BriefLocal?

Most meeting AI tools force an ugly trade-off: **upload confidential calls to cloud servers** (Otter, Fireflies, Granola) or **fight manual Ollama/GGUF/FFmpeg setups** that choke 8 GB–16 GB laptops.

**BriefLocal** runs a complete **dual-quantized pipeline** straight on your machine with **0 bytes of audio or notes leaving your device** and **\$0/token API cost**:

| Capability | Cloud AI Tools (Otter / Granola) | Typical OSS Tools (Meetily / MacWhisper) | **BriefLocal** |
| :--- | :---: | :---: | :---: |
| **Audio & Transcripts Never Leave Device** | ❌ Cloud upload | ⚠️ Often needs external server | ✅ **100% Air-Gapped (`HF_HUB_OFFLINE=1`)** |
| **Zero-Config Setup** | ✅ SaaS | ❌ Manual Ollama / FFmpeg / GGUF | ✅ **Auto-tunes to your RAM, CPU & battery** |
| **Ask Across Past Meetings (RAG)** | 💰 Paid tiers | ❌ Isolated `.md` files | ✅ **Offline SQLite FTS5 + cited `[1]` answers** |
| **AI Coding Agent Integration** | ❌ Zapier/webhooks | ❌ None | ✅ **Built-in Read-Only MCP Server (stdio)** |
| **Extensible Local Model Hub** | ❌ Locked models | ⚠️ Manual CLI | ✅ **1-Click Quantize & Run any HF Repo** |
| **Pricing** | `$17–$30/mo` | Freemium / Paid Pro | ✅ **100% Free & Open Source** |

---

## Highlights

- **2-Pass Grounded Summarizer (`src/brieflocal/pipeline.py`)** — Segments multi-speaker transcripts by overlapping speaker turns preserving `Name:` labels, runs Pass-1 low-temperature (`0.0`) JSON fact/action extraction per chunk, deduplicates across chunks, renders the Pass-2 grounded brief, and verifies assigned owners and explicit deadlines/times against raw transcript speakers and text.
- **Native macOS CoreAudio Voice Studio** — Zero-Homebrew Swift `AVAudioRecorder` capture (`mic_recorder.swift`) with live `MM:SS` timer, real-time dB meter, `.m4a`/`.mp3`/`.wav` import via macOS `afconvert`, and 1-click spoken demo synthesis (`say`).
- **Dual-Quantized Edge Inference** — Runs **INT8 Whisper** on CPU (`19.0×` real-time) alongside **4-bit / 8-bit Apple MLX LLMs** on Metal GPU (`138–167 tok/s`) inside `< 850 MB` combined RAM.
- **6 ASR-Hardened Meeting Workflows** — `Minutes`, `Risk Radar`, `Exec Recap`, `Action Items`, `Follow-Up Email`, and `Tone Polisher` tuned for noisy speech transcripts.
- **Cross-Meeting Memory (`Ask`)** — Queries months of saved calls offline with SQLite FTS5 BM25 retrieval + local LLM synthesis and unified **Open Action Items** tracking.
- **Schema-Enforced Extraction + Obsidian Vault** — Extracts `summary`, `decisions`, `action_items`, `risks`, and `quotes`, and writes YAML-frontmatter `.md` files straight to `~/BriefLocal Vault`.
- **Gemini-Inspired 3-Tier Responsive UI** — Automatically adapts across **Mobile (`<640px`)**, **Tablet (`640–1023px`)**, and **Desktop (`>=1024px`)**.

---

## Architecture

```mermaid
flowchart LR
    A["Mac Mic / Audio File<br/>(Swift CoreAudio · 16 kHz WAV)"] --> B["INT8 Whisper STT<br/>(faster-whisper + Silero VAD · 19× RT)"]
    B --> C["Turn Chunking<br/>(16 turns · 3 overlap · Name: labels)"]
    C --> D["Pass 1 JSON Extract<br/>(4-bit MLX · temp 0.0)"]
    D --> E["Dedup & Grounding<br/>(Owner & Deadline Regex Check)"]
    E --> F["Pass 2 Brief & Exports<br/>(SQLite FTS5 · Obsidian .md · MCP)"]
```

---

<h2 id="benchmarks">Real Apple Silicon M2 Benchmarks</h2>

Measured directly on a **MacBook Air M2 (16 GB Unified Memory)** using `mlx==0.32.5`, `mlx-lm==0.32.2`, and `faster-whisper==1.2.1`:

### 1. Local LLM Quantization (`Qwen/Qwen2.5-0.5B-Instruct`, `group_size=64`)

| Variant | Precision | Disk Size | Compression | Peak Metal RAM | Speed | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original BF16/FP16 | `16-bit` | `953.3 MB` | `1.00×` | `1071.7 MB` | `71.4 tok/s` | `1.00×` |
| MLX 8-bit (`q8`) | `8-bit` | `511.7 MB` | `1.86×` | `651.5 MB` | `114.1 tok/s` | `1.60×` |
| **MLX 4-bit (`q4`)** | **`4-bit`** | **`276.1 MB`** | **`3.45×`** | **`416.6 MB`** | **`137.9 tok/s`** | **`1.93×`** |

> During interactive Studio sessions, 4-bit MLX reaches **`165–167 tok/s`**. Full telemetry in [benchmarks/BENCHMARK.md](benchmarks/BENCHMARK.md).

### 2. Offline Speech-to-Text (`faster-whisper` INT8 + Silero ONNX VAD)
- **Model:** `whisper-tiny.en` (`INT8`, ~39 MB)
- **Measured on 27.6s spoken 16 kHz WAV:** `1.45s` latency (**`19.0×` real-time**)

---

<h2 id="model-hub--device-tuning">Per-Device Auto-Tuning & Extensible Model Hub</h2>

BriefLocal inspects your RAM, CPU core count, and battery/AC state on startup (`hardware.py`) and lets you switch or quantize **any Hugging Face model** in **Settings -> Local LLM Model Hub**:

| Device Tier | Auto-Selected LLM | Whisper STT | Context Cap |
| :--- | :--- | :--- | :---: |
| **8 GB / Battery `<30%`** | `Qwen 2.5 0.5B (4-bit)` · `276 MB` | `tiny.en` (`INT8`) | `5,000` chars |
| **16 GB (M1 / M2 / M3)** | `Qwen 2.5 3B (4-bit)` (or `Qwen 2.5 7B (4-bit)` in Model Hub) | `base.en` (`INT8`) | `12,000` chars |
| **24+ GB Workstation** | `Qwen 2.5 3B (4-bit)` or `Gemma 2 2B (4-bit)` | `small.en` (`INT8`) | `16,000` chars |

Quantize any custom Hugging Face repo into a local MLX model from the UI (**Add Custom Model**) or CLI:

```bash
uv run python src/brieflocal/quantize.py --model Qwen/Qwen2.5-1.5B-Instruct --bits 4 --name qwen2.5-1.5b-4bit
```

---

<h2 id="qlora-finetuning">Custom QLoRA Fine-Tuning & Retraining (Google Colab + Apple MLX)</h2>

<p>
  <a href="https://colab.research.google.com/github/kartikpathak100/brieflocal/blob/main/notebooks/brieflocal_colab_finetune.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
</p>

Train and retrain **Qwen 2.5 3B / 7B Instruct** on BriefLocal's grounded 2-pass meeting extraction & plain-prose TL;DR dataset (`training_data/`) on free **Google Colab T4/L4/A100 GPUs** or locally on **Apple Silicon MLX**, then deploy as `qwen2.5-3b-brieflocal-4bit`:

- **Dataset (`training_data/`):** `30` domain scenarios across `10` tracks + `2` real-world benchmark transcripts → **`64` validated Pass-1 JSON / Pass-2 TL;DR chat examples** (`48` train / `8` valid / `8` held-out test), plus a **`68`-example `v2` hard-negative split** (`training_data/v2/train.jsonl`) targeting pace-note exclusion, raw-dict prevention, and root-cause vs. partial-workaround separation.
- **Measured Base `Qwen 2.5 3B (4-bit)` Baseline (`benchmarks` via `eval_harness.py`):** `88.75%` composite score (`100.0%` JSON valid · `100.0%` zero dict leaks · `100.0%` zero duplicate sections · `75.0%` root-cause recall · `58.3%` owner accuracy · `7.55s` avg latency · `2317.78 MB` peak RAM on M2) — targeted directly by Round-1 (`v1`) and Round-2 (`v2`) QLoRA fine-tuning.
- **Google Colab NVIDIA A100-SXM4-40GB Training & Retraining Results ([`benchmarks/colab_a100_finetune_report.json`](benchmarks/colab_a100_finetune_report.json)):** Trained `Qwen/Qwen2.5-7B-Instruct` (`4-bit NF4`, `bf16`, `LoRA r=16, alpha=32`) directly on Google Colab:

| Training Round | Epochs | Runtime | Train Loss | Held-Out Eval Loss | Held-Out Token Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Round 1 (`v1` Baseline QLoRA)** | `3` | `68.76s` | `2.2756` | `2.0230` | `59.50%` |
| **Round 2 (`v2` Hard-Negative Retrain)** | `2` | `41.46s` | **`1.8485`** (`-0.427`) | **`1.7924`** (`-0.231`) | **`63.29%`** (`+3.79%`) |

- **Google Colab Cloud GPU Workflow ([`notebooks/brieflocal_colab_finetune.ipynb`](notebooks/brieflocal_colab_finetune.ipynb)):** Auto-detects Colab VRAM (`T4` 16 GB → `Qwen2.5-3B-Instruct`, `L4`/`A100` 22 GB+ → `Qwen2.5-7B-Instruct`), runs Round-1 QLoRA + Round-2 hard-negative retraining with `peft`/`trl`/`bitsandbytes`, saves checkpoints directly or to Google Drive, and converts back to 4-bit Apple MLX (`qwen2.5-3b-brieflocal-4bit`):

```bash
# Convert Colab-merged HF checkpoint into 4-bit Apple MLX for BriefLocal Model Hub:
uv run python -m mlx_lm convert \
  --hf-path /path/to/qwen2.5-brieflocal-merged \
  --mlx-path models/qwen2.5-3b-brieflocal-4bit -q --q-bits 4 --q-group-size 64

# Publish your trained LoRA adapter + metrics card to Hugging Face Hub:
uv run python -m brieflocal.publish_hf \
  --repo-id kartikpathak100/brieflocal-qwen2.5-7b-lora \
  --adapter-dir adapters/colab-qwen2.5-7b-v2
```

- **Download Pre-Trained Weights (`v0.2.0` GitHub Release):** [`brieflocal-7b-lora-v2.zip`](https://github.com/kartikpathak100/brieflocal/releases/tag/v0.2.0) (keep binary `.safetensors` in Releases & Hugging Face Hub rather than Git history).

---

<h2 id="quickstart">Quickstart (Apple Silicon macOS)</h2>

```bash
git clone https://github.com/kartikpathak100/brieflocal.git
cd brieflocal
uv sync

# 1. Quantize Qwen2.5-0.5B locally to 4-bit & 8-bit MLX (one-time)
uv run python src/brieflocal/quantize.py

# 2. Cache INT8 Whisper tiny.en weights locally (one-time)
uv run python -c "from pathlib import Path; from brieflocal.stt_engine import download_model; download_model('tiny.en', Path('models'))"

# 3. Run the 94-test verification suite
uv run pytest -v

# 4. Launch BriefLocal Studio (native window or loopback browser)
uv run flet run src/main.py
# or
uv run flet run --web src/main.py
```

---

<details>
<summary><strong>🔌 Connect Claude Desktop or Cursor via Local MCP Server</strong></summary>

Expose `search_meetings`, `list_action_items`, `get_meeting`, and `list_meetings` (strictly read-only) over stdio JSON-RPC:

```json
{
  "mcpServers": {
    "brieflocal": {
      "command": "/ABSOLUTE/PATH/TO/brieflocal/.venv/bin/python",
      "args": ["/ABSOLUTE/PATH/TO/brieflocal/src/brieflocal/mcp_server.py"]
    }
  }
}
```

</details>

<details>
<summary><strong>📁 Project Structure</strong></summary>

```text
brieflocal/
├── src/
│   ├── main.py                      # Loopback + offline-enforced Flet entrypoint
│   └── brieflocal/
│       ├── native/mic_recorder.swift# Zero-Homebrew AVFoundation 16 kHz WAV recorder
│       ├── voice_recorder.py        # CoreAudio capture, afconvert import & say demo
│       ├── stt_engine.py            # Offline INT8 faster-whisper + Silero VAD
│       ├── model_registry.py        # Built-in & custom HF model catalog + RAM fit
│       ├── quantize.py              # MLX 4-bit/8-bit quantizer & benchmark suite
│       ├── trainer.py               # Grounded JSONL dataset builder & MLX QLoRA trainer
│       ├── eval_harness.py          # Held-out 2-pass evaluation harness (Base/v1/v2)
│       ├── publish_hf.py            # Hugging Face Hub uploader & YAML model card generator
│       ├── pipeline.py              # 2-pass turn-chunked summarizer & grounding check
│       ├── llm_engine.py            # Thread-safe MLX inference & 6 meeting workflows
│       ├── hardware.py              # Per-device RAM/CPU/battery auto-tuner
│       ├── structured.py            # JSON schema extraction + deterministic fallback
│       ├── memory.py                # SQLite FTS5 cross-meeting RAG & action tracker
│       ├── vault.py                 # Obsidian YAML-frontmatter Markdown exporter
│       ├── mcp_server.py            # Read-only stdio MCP server
│       ├── storage.py               # Local SQLite prefs & brief store (0600 perms)
│       └── ui.py                    # Gemini-inspired 3-tier responsive Flet UI
├── notebooks/                       # Google Colab T4/L4/A100 QLoRA fine-tuning notebook
├── training_data/                   # Grounded Pass-1/Pass-2 JSONL splits (v1 + v2)
├── benchmarks/                      # Real M2 quantization JSON + Markdown reports
├── tests/                           # 94 automated tests (unit, edge-case, QLoRA, MLX, STT)
├── STRATEGY.md                      # Competitive analysis & roadmap
├── PRIVACY.md & TERMS.md            # Local privacy guarantees & AI disclaimers
└── THIRD_PARTY_NOTICES.md           # Apache-2.0, MIT, BSD-3, MPL-2.0 disclosures
```

</details>

---

## Privacy & Licensing

- **Zero Telemetry / 0600 Permissions:** Notes, audio recordings (auto-deleted after transcription by default), and SQLite databases stay inside `~/.brieflocal/` with user-only `0700`/`0600` permissions. See [PRIVACY.md](PRIVACY.md) and [TERMS.md](TERMS.md).
- **Apache-2.0 Open Source:** BriefLocal is licensed under [Apache-2.0](LICENSE). Model & dependency attributions are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
