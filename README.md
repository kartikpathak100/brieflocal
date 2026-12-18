<div align="center">

<img src="docs/hero-banner.svg" alt="BriefLocal — 100% Offline, Grounded Meeting AI for Apple Silicon" width="100%" />

<br /><br />

**Your meetings, quantized and searchable on-device — zero cloud, zero Ollama setup, zero paywall.**

<p>
  <a href="https://github.com/kartikpathak100/brieflocal/stargazers">
    <img src="https://img.shields.io/github/stars/kartikpathak100/brieflocal?style=for-the-badge&color=FBBF24&labelColor=111827" alt="GitHub Stars" />
  </a>
  <a href="https://github.com/kartikpathak100/brieflocal/releases/tag/v0.2.0">
    <img src="https://img.shields.io/badge/Release-v0.2.0_LoRA_Weights-6366F1?style=for-the-badge&labelColor=111827" alt="Release v0.2.0" />
  </a>
  <a href="https://huggingface.co/kartikpathak100/brieflocal-qwen2.5-7b-lora">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-Qwen2.5--7B_LoRA-FFD21E?style=for-the-badge&labelColor=111827" alt="Hugging Face Model" />
  </a>
  <a href="https://github.com/kartikpathak100/brieflocal/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/kartikpathak100/brieflocal/ci.yml?branch=main&style=for-the-badge&label=CI&labelColor=111827" alt="GitHub Actions CI" />
  </a>
  <a href="https://colab.research.google.com/github/kartikpathak100/brieflocal/blob/main/notebooks/brieflocal_colab_finetune.ipynb">
    <img src="https://img.shields.io/badge/Colab-A100_QLoRA_v2-F97316?style=for-the-badge&logo=googlecolab&logoColor=white&labelColor=111827" alt="Open in Colab" />
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/License-Apache--2.0-6366F1?style=flat-square" alt="Apache-2.0 License" />
  <img src="https://img.shields.io/badge/Apple_Silicon-MLX_4--bit_%2F_8--bit-34D399?style=flat-square&logo=apple&logoColor=white" alt="Apple Silicon MLX" />
  <img src="https://img.shields.io/badge/Whisper_STT-INT8_CTranslate2-38D5F2?style=flat-square" alt="INT8 Whisper" />
  <img src="https://img.shields.io/badge/Tests-110_Passed-81C995?style=flat-square" alt="110 Tests Passed" />
  <img src="https://img.shields.io/badge/MCP-Read--Only_JSON--RPC-9B72CB?style=flat-square" alt="MCP Ready" />
  <img src="https://img.shields.io/badge/Air--Gapped-HF__HUB__OFFLINE%3D1-10B981?style=flat-square" alt="Offline Enforced" />
</p>

<p>
  <a href="#why-brieflocal">Why BriefLocal</a> ·
  <a href="#system-architecture">Deep Architecture</a> ·
  <a href="#2-pass-grounded-summarizer">2-Pass Grounding</a> ·
  <a href="#benchmarks">M2 &amp; A100 Benchmarks</a> ·
  <a href="#qlora-finetuning">Colab QLoRA &amp; Weights</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="TUTORIAL.md">Tutorial</a> ·
  <a href="docs/se/INDEX.md">SE Docs (SRS/SDD)</a> ·
  <a href="STRATEGY.md">Competitive Strategy</a>
</p>

<br />

<img src="docs/preview-studio.png" alt="BriefLocal Gemini-inspired Dark Studio UI" width="880" />

</div>

---

<h2 id="why-brieflocal">Why BriefLocal Exists</h2>

Most meeting AI tools force an uncomfortable compromise: **ship confidential calls to third-party clouds** (Otter, Fireflies, Granola) or **fight brittle Ollama/GGUF/FFmpeg setups** where small local 3B models hallucinate times, miss root blockers, print raw JSON/Python dicts into notes, and confuse partial workarounds with actual fixes.

**BriefLocal** solves all four problems in one self-contained Apple Silicon workspace with **zero cloud API cost**, **zero paywall**, and **verified deterministic grounding**:

| Capability | Cloud SaaS (Otter / Fireflies / Granola) | Typical OSS Meeting Tools | **BriefLocal** |
| :--- | :---: | :---: | :---: |
| **Runtime Privacy Guarantee** | ❌ Audio & notes leave device | ⚠️ Depends on external server | ✅ **`HF_HUB_OFFLINE=1` + `127.0.0.1` loopback** |
| **Small-Model Accuracy (3B–7B)** | ✅ Cloud GPT/Claude | ❌ Raw single-pass hallucination | ✅ **4-Stage 2-Pass Grounded Validator** |
| **Setup & Device Tuning** | ✅ SaaS login | ❌ Manual Ollama / FFmpeg / GGUF | ✅ **Hardware Auto-Tuner + Swift CoreAudio** |
| **Cross-Meeting Memory** | 💰 Paid enterprise tiers | ❌ Siloed Markdown dumps | ✅ **SQLite WAL + FTS5 BM25 RAG + Actions** |
| **Coding Agent Integration** | ❌ Proprietary webhooks | ❌ None | ✅ **Read-Only stdio MCP Server (v2024-11-05)** |
| **Custom Task Fine-Tuning** | ❌ Closed weights | ❌ Not included | ✅ **64/68-Pair Grounded QLoRA + Colab + HF** |
| **License & Pricing** | `$17–$30 / mo` | Freemium / Paid Pro | ✅ **100% Free · Apache-2.0** |

---

<h2 id="system-architecture">Deep System Architecture — How BriefLocal Works Under the Hood</h2>

BriefLocal splits local inference intentionally across Apple Silicon's **CPU**, **Neural/SIMD vector units**, and **Metal GPU** so audio capture, transcription, structured LLM extraction, and RAG stay inside Unified Memory without thermal throttling or PyAV ABI crashes.

```mermaid
flowchart LR
    subgraph Capture["1 · Native Audio Capture"]
        A["Mac Mic / System File<br/>(.wav .m4a .mp3 .aac .caf .flac .aiff)"] --> B["Swift AVAudioRecorder (mic_recorder.swift)<br/>or /usr/bin/afconvert → LEI16@16000 Mono"]
    end

    subgraph STT["2 · CPU INT8 Speech-to-Text"]
        B --> C["load_wav_array() (Pure stdlib wave+numpy)<br/>16 kHz float32 · No PyAV dependency"]
        C --> D["faster-whisper INT8 (cpu_threads tuned)<br/>+ Silero VAD (400 ms min silence)"]
    end

    subgraph LLM["3 · Metal GPU 2-Pass Grounded LLM"]
        D --> E["pipeline.py: Turn Chunking<br/>16 turns · 3 overlap · ≤4,800 chars"]
        E --> F["MLX 4-bit / 8-bit Metal Inference<br/>Pass 1 JSON (T=0.0) → Ground Check → Pass 2 TL;DR"]
    end

    subgraph Memory["4 · Persistent Local Knowledge"]
        F --> G["SQLite WAL + FTS5 (memory.db)<br/>90-word chunks · 20-word overlap · Actions"]
        F --> H["Obsidian Vault (~/BriefLocal Vault)<br/>YAML Frontmatter .md Notes"]
        G --> I["stdio MCP Server (mcp_server.py)<br/>Claude Desktop · Cursor"]
    end
```

### Design Decisions That Matter

1. **Zero-Homebrew Audio Pipeline (`src/brieflocal/voice_recorder.py`, `mic_recorder.swift`):**
   - Compiles `mic_recorder.swift` lazily once via macOS `/usr/bin/swiftc -O` to record 16 kHz WAV directly through Apple `AVFoundation`, avoiding Homebrew/PortAudio/FFmpeg install friction.
   - Normalizes imported `.m4a`/`.mp3`/`.wav`/`.aac`/`.caf`/`.flac`/`.aiff` files using built-in `/usr/bin/afconvert -f WAVE -d LEI16@16000 -c 1` with `0600` file permissions.
   - `load_wav_array()` decodes 16-bit PCM WAV via Python's built-in `wave` + `numpy`, sidestepping `PyAV` C-extension ABI mismatches with `faster-whisper`.

2. **CPU-vs-GPU Heterogeneous Scheduling (`stt_engine.py` + `llm_engine.py`):**
   - Runs **CTranslate2 INT8 Whisper** strictly on **CPU** (`compute_type="int8"`, `num_workers=1`, thread-safe `_STT_LOCK`) so Metal GPU VRAM/bandwidth stays reserved cleanly for **4-bit/8-bit Apple MLX** (`_MLX_LOCK`).
   - Automatically calls `mx.clear_cache()` after two-pass pipelines or long generations (`> 256` tokens) so peak Unified Memory resets immediately after every run.

3. **Context & Token Budgeting (`storage.py`, `llm_engine.py`, `pipeline.py`, `structured.py`):**
   - Output cap scales cleanly up to **`4,096` tokens** (`1,536` default; slider `256–4,096` in Settings), with `MAX_INPUT_CHARS = 24,000`, per-chunk extraction limit `max_chars_per_chunk = 4,800`, Pass-1 JSON budget `1,024` tokens, Pass-2 TL;DR budget `256` tokens, cross-meeting Q&A budget `1,024` tokens, and structured JSON schema extraction budget `1,024` tokens.

---

<h2 id="2-pass-grounded-summarizer">Deep Dive: The 4-Stage 2-Pass Grounded Summarizer</h2>

When a local 0.5B–7B model summarizes a noisy multi-speaker meeting in **one raw pass**, five failure modes appear reliably: it drops the underlying technical blocker in favor of temporary workarounds, leaks raw JSON/Python dicts into bullet lists, assigns action items to the person speaking about a meeting time rather than the owner, invents ungrounded clock times, or duplicates sections.

For `executive_recap` and `meeting_minutes` transcripts with `count_speaker_turns >= 3`, `LocalLLMEngine.run()` routes execution through [`run_two_pass_pipeline()`](src/brieflocal/pipeline.py):

```mermaid
flowchart TD
    S0["Raw Transcript"] --> S1["Stage 1 · Turn-Aware Chunking<br/>segment_by_speaker_turns(max_turns=16, overlap=3, max_chars=4800)<br/>Keeps single & two-word `Name:` labels + continuation lines attached"]
    S1 --> S2["Stage 2 · Pass-1 Low-Temp JSON Extraction (Per Chunk)<br/>temperature=0.0 · prefill='{&quot;root_causes&quot;: ' · max_tokens=1024<br/>_coerce_pass1_record(): promotes misplaced action dicts, strips raw dict strings"]
    S2 --> S3["Stage 3 · Cross-Chunk Merge & Deduplication<br/>Jaccard >= 0.72 for claims · Jaccard >= 0.65 per owner for actions<br/>Upgrades deadline='none' when a later overlapping chunk states a concrete time"]
    S3 --> S4["Stage 4 · Deterministic Grounding Check (ground_check)<br/>• Owner check against exact speakers + parenthetical role stripping<br/>• _HOUSEKEEPING_ACTION_RE filters pace notes ('Keep this quick...')<br/>• _canonical_time_tokens (:00 equivalence 4:00 PM↔4 PM, words thirty↔30)<br/>• Drops claims with ungrounded explicit weekdays or clock times"]
    S4 --> S5["Pass 2 · Bounded Plain-Prose TL;DR & Markdown Render<br/>_sanitize_tldr() strips headers/bullets/dicts + verifies TL;DR times against raw text<br/>Falls back deterministically from grounded facts on ungrounded TL;DR"]
```

### Real Failure Modes Caught & Fixed Deterministically

| Failure Observed on Local 3B Models | Root Cause in Naive Single-Pass | BriefLocal Deterministic Safeguard (`src/brieflocal/pipeline.py`) |
| :--- | :--- | :--- |
| **Duplicate Sections (`Root Blocker` → `Action Items` printed twice)** | Small instruct models ignore "TL;DR only" and emit full Markdown sections inside Pass 2 | `_sanitize_tldr()` strips `TL;DR` prefixes, truncates before any heading (`###`) or list marker, rejects `{`/`}`, and caps to 2 sentences |
| **Literal `{'owner': 'Aarav', 'task': ...}` inside Key Decisions** | Model outputs action dicts inside `final_decisions`, stringified by `str(x)` | `_coerce_pass1_record()` unpacks dicts cleanly, promotes valid `{owner, task}` entries into `action_items`, and rejects `_looks_like_raw_dict()` |
| **Pace Notes Turned Into Action Items** | Opening lines like `"Aarav: Keep this quick, demo at 4 PM"` parsed as tasks | Prompt rules + `_HOUSEKEEPING_ACTION_RE` drop pace/housekeeping notes cleanly and log in `GroundingReport.grounding_issues` |
| **False-Positive Time Rejections vs. True Hallucinations** | Strict string equality fails on `2:00 PM` vs `2 PM` or `thirty days` vs `30 days` | `_canonical_time_tokens()` normalizes `:00` suffixes and `_NUM_WORD_MAP` words while keeping non-zero minutes (`1:30 PM` vs `1 PM`) strictly distinct |
| **Missed Root Causes When Pass-1 JSON Fails** | Empty catch or brittle regex skips timeout/validation blockers | `_fallback_extract_chunk()` preserves root-cause lines (`timed out`, `malformed`, `strict validation`, `unindexed`, `blocker`, `spike`) cleanly |

---

<h2 id="benchmarks">Real Benchmarks (Apple M2 &amp; Google Colab NVIDIA A100)</h2>

### 1. Local LLM Quantization — MacBook Air M2 (16 GB Unified Memory)
Measured with `mlx==0.32.5`, `mlx-lm==0.32.2`, `group_size=64`, affine quantization (`benchmarks/BENCHMARK.md`):

| Model Variant | Precision | Disk Size | Compression | Peak Metal RAM | Benchmark Speed | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-0.5B-Instruct` | `16-bit BF16` | `953.3 MB` | `1.00×` | `1071.7 MB` | `71.4 tok/s` | `1.00×` |
| `Qwen 2.5 0.5B` (MLX `q8`) | `8-bit` | `511.7 MB` | `1.86×` | `651.5 MB` | `114.1 tok/s` | `1.60×` |
| **`Qwen 2.5 0.5B` (MLX `q4`)** | **`4-bit`** | **`276.1 MB`** | **`3.45×`** | **`416.6 MB`** | **`137.9 tok/s`** | **`1.93×`** |

> Interactive Studio generation on M2 hits **`165–167 tok/s`** on `q4` 0.5B. On `Qwen 2.5 3B (4-bit)`, full 2-pass grounded extraction runs inside **`2.3–2.4 GB` peak Metal RAM** (`8.84s` total end-to-end on the 19-turn dashboard outage transcript with `100%` grounding).

### 2. Offline Speech-to-Text (`faster-whisper` INT8 + Silero VAD)
- **Model:** `whisper-tiny.en` (`INT8 CTranslate2`, ~39 MB on disk)
- **Measured on `27.6s` spoken 16 kHz mono WAV:** **`1.45s` total latency (`19.0×` real-time)**

---

<h2 id="model-hub--device-tuning">Per-Device Hardware Auto-Tuning &amp; Model Hub</h2>

On startup, `hardware.py` inspects Apple Silicon chip model, Unified Memory (`sysctl hw.memsize`), physical CPU cores, and AC/battery percentage (`pmset -g batt`), selecting an OOM-safe profile automatically while letting you switch or quantize **any Hugging Face model** in **Settings → Local LLM Model Hub**:

| Device Profile | Auto-Selected LLM Priority | Whisper STT | STT Threads | Context Cap |
| :--- | :--- | :--- | :---: | :---: |
| **`< 12 GB` RAM or Battery `< 30%`** | `qwen2.5-0.5b-4bit` (`276 MB`, `min_ram=4 GB`) | `tiny.en` (`INT8`) | `cpu_cores // 2` (`2–6`) | `5,000` chars |
| **`12–23.9 GB` RAM (M1/M2/M3 16 GB)** | `qwen2.5-3b-brieflocal-4bit` → `qwen2.5-3b-4bit` → `1.5B` → `0.5B q8` | `base.en` (`INT8`) | `cpu_cores // 2` (`2–6`) | `12,000` chars |
| **`24+ GB` Workstation (Pro / Max)** | `qwen2.5-3b-brieflocal-4bit` → `qwen2.5-3b-4bit` → `gemma-2-2b-4bit` | `small.en` (`INT8`) | `cpu_cores // 2` (`2–6`) | `16,000` chars |

Quantize any custom Hugging Face repo straight to 4-bit / 8-bit MLX from the **Model Hub UI** or CLI:

```bash
uv run python src/brieflocal/quantize.py --model Qwen/Qwen2.5-1.5B-Instruct --bits 4 --name qwen2.5-1.5b-4bit
```

---

<h2 id="qlora-finetuning">Custom Grounded Dataset, QLoRA Retraining &amp; Public Weights</h2>

<p>
  <a href="https://github.com/kartikpathak100/brieflocal/releases/tag/v0.2.0">
    <img src="https://img.shields.io/badge/Download_Weights-GitHub_Release_v0.2.0-6366F1?style=for-the-badge&logo=github" alt="Download v0.2.0 Weights" />
  </a>
  <a href="https://huggingface.co/kartikpathak100/brieflocal-qwen2.5-7b-lora">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97_Hugging_Face-kartikpathak100%2Fbrieflocal--qwen2.5--7b--lora-FFD21E?style=for-the-badge" alt="Hugging Face Model" />
  </a>
  <a href="https://colab.research.google.com/github/kartikpathak100/brieflocal/blob/main/notebooks/brieflocal_colab_finetune.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
</p>

To stop small open-weights models from confusing workarounds, pace notes, and hallucinated deadlines, BriefLocal pairs its deterministic validator with a **grounded 2-pass fine-tuning curriculum**:

1. **Multi-Domain Synthetic + Gold Dataset (`training_data/`):** `30` synthesized multi-speaker scenarios across 10 domains (SRE War Room, DB Migrations, Frontend Launch, ETL Pipelines, Security Triage, Enterprise SaaS, Sprint Planning, Legal/NDA, Edge AI, Finance/Ops) + `2` real-world gold transcripts → validated through `ground_check()` into **`64` chat examples** (`48` train / `8` valid / `8` held-out test), plus a **`68`-example `v2` hard-negative retraining set** (`training_data/v2/train.jsonl`) keeping `valid` and `test` splits strictly unchanged.
2. **Held-Out Base `Qwen2.5-3B (4-bit)` Benchmark (`eval_harness.py`):** Measured on the unseen 4-scenario held-out suite — **`88.75%` composite score** (`100.0%` JSON valid, `100.0%` zero dict leaks, `100.0%` zero dup sections, **`75.0%`** root-cause recall, **`58.3%`** owner accuracy, `7.55s` avg latency, `2317.78 MB` peak RAM).
3. **Two-Round Google Colab `NVIDIA A100-SXM4-40GB` Training Results ([`colab_a100_finetune_report.json`](benchmarks/colab_a100_finetune_report.json)):** Trained **`Qwen/Qwen2.5-7B-Instruct`** (`4-bit NF4`, `bf16`, `LoRA r=16, alpha=32`, `<|endoftext|>` padding):

| Training Round | Epochs | Runtime | Train Loss | Held-Out Eval Loss | Held-Out Token Accuracy | Eval Entropy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 1 (`v1` Baseline QLoRA)** | `3` | `68.76s` | `2.2756` | `2.0230` | `59.50%` | `2.3470` |
| **Round 2 (`v2` Hard-Negative Retrain)** | `2` | `41.46s` | **`1.8485`** (`-0.427`) | **`1.7924`** (`-0.231`) | **`63.29%`** (`+3.79%`) | **`1.9246`** |

### Use or Convert the Pre-Trained Weights
- **Hugging Face Hub:** [`kartikpathak100/brieflocal-qwen2.5-7b-lora`](https://huggingface.co/kartikpathak100/brieflocal-qwen2.5-7b-lora) (PEFT/QLoRA `adapter_model.safetensors`, tokenizer & A100 benchmarks).
- **Direct Download (`v0.2.0` Release):** Grab [`brieflocal-7b-lora-v2.zip`](https://github.com/kartikpathak100/brieflocal/releases/tag/v0.2.0) (`~61.9 MB`, extracts `adapter_model.safetensors`, `adapter_config.json`, tokenizer, and metrics).
- **Retrain Yourself on Free/Pro Colab GPUs:** Open [`notebooks/brieflocal_colab_finetune.ipynb`](notebooks/brieflocal_colab_finetune.ipynb) — automatically selects `Qwen2.5-3B-Instruct` on `T4` (16 GB) or `Qwen2.5-7B-Instruct` on `L4`/`A100` (22 GB+), handles TRL v4 & v5 signatures safely, and exports weights directly or to Google Drive.
- **Convert Merged Checkpoint to 4-bit Apple MLX & Publish to Hugging Face Hub:**

```bash
# Convert merged HF weights into 4-bit MLX inside models/qwen2.5-3b-brieflocal-4bit:
uv run python -m mlx_lm convert \
  --hf-path /path/to/qwen2.5-brieflocal-merged \
  --mlx-path models/qwen2.5-3b-brieflocal-4bit -q --q-bits 4 --q-group-size 64

# Publish adapter + YAML Model Card & A100 benchmarks to Hugging Face Hub:
uv run python -m brieflocal.publish_hf \
  --repo-id kartikpathak100/brieflocal-qwen2.5-7b-lora \
  --adapter-dir adapters/colab-qwen2.5-7b-v2
```

---

<h2 id="memory-rag-mcp">Cross-Meeting SQLite FTS5 RAG, Obsidian Vault &amp; MCP Server</h2>

- **Hybrid Semantic + FTS5 Cross-Meeting Memory (`src/brieflocal/embeddings.py`, `src/brieflocal/memory.py`):** Indexes transcripts and briefs into `90`-word chunks across SQLite `FTS5` + `256`-dim dense vectors (`chunk_vectors`) fused via Reciprocal Rank Fusion (`search --mode hybrid|semantic|keyword`), tracks overdue actions (`list_open_actions`), and reconstructs chronological `get_decision_history` timelines with reversal detection.
- **Evidence-Anchored Schema Guardrails (`src/brieflocal/structured.py`):** Enforces versioned JSON (`JSON_SCHEMA`), strips duplicate deadlines/actions, normalizes speaker names, and verifies verbatim transcript quotes/timestamps (`anchor_evidence`), automatically flagging unverified quotes as `low` confidence.
- **Codebase Glossary, Vault Sync & Issue Exporters (`src/brieflocal/glossary.py`, `src/brieflocal/vault.py`, `src/brieflocal/exporter.py`, `src/brieflocal/watcher.py`):** Scans repo files/branches and custom vocabularies to fix ASR typos (`fix_transcript_typos`) and link action items to workspace files, watches folders for `.vtt`/`.srt`/audio drops (`watch`), syncs Git/Obsidian `INDEX.md` + `[[@Speaker]]` wiki-links (`sync-vault`), and exports actions to `TODO.md`, `gh issue create`, or Linear (`export`).
- **100% Free, Zero-Config Local MCP (`src/brieflocal/mcp_config.py`, `src/brieflocal/mcp_server.py`):** Registers read-only stdio JSON-RPC (`2024-11-05`) into Claude Desktop, Cursor, Claude Code, or Windsurf in one command, exposing 10 tools (`search_meetings`, `list_open_actions`, `get_decision_history`, `link_meeting_to_repo`, `get_structured_brief`, etc.), static resources (`meeting://latest`, `brieflocal://...`), and dynamic resource templates (`meeting://{id}`, `meeting://{id}/transcript`).

```bash
# Zero-config 1-command install for Claude Desktop, Cursor, Claude Code, or Windsurf:
brieflocal mcp install --client claude
brieflocal mcp install --client cursor
brieflocal mcp install --client print   # Inspect generated JSON without writing
```

---

<h2 id="quickstart">CLI &amp; MCP Quickstart (Lightweight Context Engine)</h2>

Use BriefLocal as a fast, zero-GUI CLI alongside any audio recorder — or launch the optional local Flet UI:

```bash
git clone https://github.com/kartikpathak100/brieflocal.git
cd brieflocal
uv sync
uv pip install --python .venv/bin/python -e .

# 1. Distill, ingest (.m4a/.wav/.vtt/.srt/.txt), or watch a drop folder with codebase glossary linking
cat notes.txt | .venv/bin/brieflocal distill - --repo . --json --save --title "Launch Sync"
.venv/bin/brieflocal ingest meeting.vtt --repo . --export-md --json
.venv/bin/brieflocal watch ~/Recordings --once --repo . --export-md

# 2. Hybrid search, overdue actions, decision history & reversals, and task exports
.venv/bin/brieflocal search "webhook retention policy" --mode hybrid --json
.venv/bin/brieflocal history "telemetry" --json
.venv/bin/brieflocal actions --overdue --json
.venv/bin/brieflocal export --format todo --out TODO.md
.venv/bin/brieflocal export --format github --repo owner/repo   # Dry-run gh issue create commands
.venv/bin/brieflocal sync-vault

# 3. Connect Claude Desktop, Cursor, or Claude Code cleanly with zero paywall
.venv/bin/brieflocal mcp install --client claude
.venv/bin/brieflocal mcp install --client cursor

# 4. (Optional) Launch Apple Silicon MLX quantization, Whisper download & UI
uv run python src/brieflocal/quantize.py
uv run python -c "from pathlib import Path; from brieflocal.stt_engine import download_model; download_model('tiny.en', Path('models'))"
uv run pytest -v
.venv/bin/brieflocal ui
```

---

<details>
<summary><strong>📁 Complete Project Structure</strong></summary>

```text
brieflocal/
├── .github/
│   ├── workflows/ci.yml              # GitHub Actions deterministic pytest workflow
│   ├── ISSUE_TEMPLATE/               # Structured bug & feature templates
│   └── PULL_REQUEST_TEMPLATE.md
├── docs/
│   ├── hero-banner.svg               # Custom dark vector header banner
│   ├── preview-studio.png            # Gemini-inspired 3-tier Studio screenshot
│   └── se/                           # IEEE SRS, SDD (UML/DFD/ER), Test Plan, RTM, SPMP & Manual
├── src/
│   ├── main.py                       # Loopback (127.0.0.1) + no_cdn Flet entrypoint
│   └── brieflocal/
│       ├── native/mic_recorder.swift # Zero-Homebrew AVFoundation 16 kHz WAV recorder
│       ├── voice_recorder.py         # CoreAudio capture, afconvert import & say demo
│       ├── stt_engine.py             # Offline INT8 faster-whisper + Silero VAD
│       ├── model_registry.py         # Built-in & custom HF catalog + RAM fit checks
│       ├── quantize.py               # MLX 4-bit/8-bit quantizer & benchmark suite
│       ├── pipeline.py               # 4-stage 2-pass summarizer & grounding validator
│       ├── llm_engine.py             # Thread-safe MLX inference & 6 meeting workflows
│       ├── trainer.py                # Grounded JSONL dataset builder & MLX QLoRA trainer
│       ├── eval_harness.py           # Held-out 2-pass evaluation harness (Base/v1/v2)
│       ├── publish_hf.py             # Hugging Face Hub uploader & YAML model card generator
│       ├── hardware.py               # Per-device RAM/CPU/battery auto-tuner
│       ├── embeddings.py             # Offline 256-dim dense semantic vectors for SQLite hybrid search
│       ├── structured.py             # Schema-clean grounded JSON (v1.0), dedup & evidence anchoring
│       ├── glossary.py               # Codebase/branch/vocab STT typo fixer & entity linker
│       ├── memory.py                 # SQLite FTS5 + vector RRF search, overdue actions & decision diffs
│       ├── vault.py                  # Git/Obsidian Markdown vault sync, INDEX.md & [[@Speaker]] links
│       ├── exporter.py               # TODO.md, GitHub Issues (`gh`), & Linear ticket exporter
│       ├── watcher.py                # .vtt/.srt caption parser & incremental drop-folder watcher
│       ├── mcp_config.py             # Zero-config Claude/Cursor/Claude Code/Windsurf MCP installer
│       ├── mcp_server.py             # Free read-only MCP server (10 tools, static & dynamic resources)
│       ├── cli.py                    # Zero-GUI-import lightweight CLI (distill, ingest, watch, export)
│       ├── storage.py                # Local SQLite prefs & brief store (0600 perms)
│       └── ui.py                     # Apple Dark HIG responsive Studio UI (mobile/tablet/desktop)
├── notebooks/
│   └── brieflocal_colab_finetune.ipynb # Colab T4/L4/A100 2-round QLoRA notebook
├── training_data/
│   ├── agent_synthesis.json          # 30 domain scenarios from 10 specialist agents
│   ├── train.jsonl / valid.jsonl / test.jsonl
│   ├── heldout_scenarios.json
│   └── v2/                           # Hard-negative retraining split (52 train / 8 valid / 8 test)
├── benchmarks/                       # M2 quantization & Colab A100 evaluation reports
├── sql/                              # SQLite DDL, FTS5 triggers, views & analytical queries
├── php_portal/                       # PHP 8 + PDO SQLite dark companion web portal
├── tests/                            # Automated tests across 11 test modules
├── CONTRIBUTING.md · SECURITY.md · CHANGELOG.md · STRATEGY.md
└── PRIVACY.md · TERMS.md · THIRD_PARTY_NOTICES.md
```

</details>

---

## Privacy, Security & Star History

- **Air-Gapped Runtime (`SECURITY.md` & `PRIVACY.md`):** Inference enforces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `local_files_only=True`, loopback `127.0.0.1` (`no_cdn=True`), `0700`/`0600` file permissions under `~/.brieflocal/`, and auto-deletes temporary voice recordings after transcription.
- **Open Source License:** Licensed under [**Apache-2.0**](LICENSE); upstream model and package notices live in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<div align="center">
  <a href="https://star-history.com/#kartikpathak100/brieflocal&Date">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=kartikpathak100/brieflocal&type=Date&theme=dark" />
      <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=kartikpathak100/brieflocal&type=Date" />
      <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=kartikpathak100/brieflocal&type=Date" width="680" />
    </picture>
  </a>
  <br />
  <sub>If BriefLocal saves you cloud API fees or protects an NDA call, consider starring the repository!</sub>
</div>
