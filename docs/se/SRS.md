# Software Requirements Specification (SRS) — BriefLocal

**Standard Reference:** IEEE Std 830-1998 / ISO/IEC/IEEE 29148:2018

---

## Document Control & Revision History

| Field | Value |
| :--- | :--- |
| **Document ID** | `SE-01` |
| **Version** | 1.0 |
| **Date** | December 2026 |
| **Author** | Kartik Pathak (Ascent), LJ Polytechnic (LJ University), Ahmedabad, India |
| **Baseline** | BriefLocal Release `v0.2.0` (`main` @ `57ffd6d`) |
| **License** | Apache-2.0 |

| Version | Date | Author | Summary of Changes |
| :--- | :--- | :--- | :--- |
| 0.1 | Dec 2026 | Kartik Pathak | Initial requirements for local audio capture, Whisper STT & MLX 4-bit summarizer |
| 0.2 | Dec 2026 | Kartik Pathak | Added 2-pass grounded validator, QLoRA fine-tuning, and 6 workflow modes |
| 1.0 | Dec 2026 | Kartik Pathak | Finalized IEEE 830 SRS covering v3 cross-meeting RAG, MCP server, glossary, vault sync, exporters, CLI, UI animations & hardened `risk_radar` rules |

---

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the functional requirements, non-functional requirements, external interfaces, constraints, and feasibility assessment for **BriefLocal** — an air-gapped, quantized, grounded meeting intelligence platform designed primarily for Apple Silicon macOS with cross-platform CLI/MCP support. It serves as the authoritative baseline for design ([SDD.md](SDD.md)), verification ([TEST_PLAN.md](TEST_PLAN.md)), and academic evaluation.

### 1.2 Scope
BriefLocal converts confidential spoken meetings, imported audio files, caption files (`.vtt`/`.srt`), and raw transcripts into:
- Verified, non-hallucinated executive briefs, decisions, blockers, risks, and action items using a **4-stage 2-pass grounded LLM pipeline** running locally on quantized open-weights models (`0.5B`–`7B`, 4-bit/8-bit MLX).
- A **persistent, offline cross-meeting memory** indexed via SQLite WAL + FTS5 BM25 + 256-dimensional dense vectors fused with Reciprocal Rank Fusion (RRF).
- **Developer-native integrations** including a free read-only stdio **Model Context Protocol (MCP)** server, codebase-aware glossary typo correction, Obsidian/Git Markdown vault sync, and `TODO.md` / GitHub Issues / Linear export.

**Out of Scope (v1.0 Baseline):** Cloud hosting/SaaS telemetry, multi-tenant user accounts, paid paywalls, cloud-side audio transcription, and destructive write/delete tools inside the MCP server.

### 1.3 Definitions, Acronyms & Abbreviations

| Term | Definition |
| :--- | :--- |
| **AEC** | Acoustic Echo Cancellation (planned enhancement for speakerphone capture) |
| **ASR / STT** | Automatic Speech Recognition / Speech-to-Text |
| **BM25 / FTS5** | Best Matching 25 lexical ranking via SQLite Full-Text Search 5 |
| **CLI** | Command-Line Interface (`brieflocal`) |
| **CoreAudio / AVFoundation** | Native macOS low-level audio capture frameworks |
| **HIG** | Apple Human Interface Guidelines |
| **INT8** | 8-bit integer quantization (used by CTranslate2 `faster-whisper`) |
| **JSON-RPC 2.0** | Stateless lightweight RPC protocol used by MCP over `stdio` |
| **KLOC / LOC** | Thousand Lines of Code / Lines of Code |
| **MCP** | Model Context Protocol (spec `2024-11-05`) for AI IDE/agent tool integration |
| **MLX** | Apple's unified-memory array/ML framework accelerated by Metal GPU |
| **QLoRA** | Quantized Low-Rank Adaptation fine-tuning technique |
| **RAG** | Retrieval-Augmented Generation |
| **RRF** | Reciprocal Rank Fusion combining keyword and dense vector search rankings |
| **VAD** | Voice Activity Detection (Silero VAD inside `faster-whisper`) |
| **WAL** | Write-Ahead Logging mode in SQLite for concurrency and crash resilience |

### 1.4 References
1. IEEE Std 830-1998 — *IEEE Recommended Practice for Software Requirements Specifications*.
2. ISO/IEC/IEEE 29148:2018 — *Systems and Software Engineering — Life Cycle Processes — Requirements Engineering*.
3. Model Context Protocol Specification (`2024-11-05`).
4. BriefLocal repository documents: [README.md](../../README.md), [TUTORIAL.md](../../TUTORIAL.md), [SECURITY.md](../../SECURITY.md), [PRIVACY.md](../../PRIVACY.md), [STRATEGY.md](../../STRATEGY.md).

### 1.5 Document Overview
Section 2 provides an overall system perspective, actors, operating environment, and constraints. Section 3 enumerates 14 detailed functional requirements (`FR-01`..`FR-14`). Section 4 covers external interfaces, Section 5 specifies 10 non-functional requirements (`NFR-01`..`NFR-10`), and Section 6 documents the four-dimensional feasibility study.

---

## 2. Overall Description

### 2.1 Product Perspective
BriefLocal is a standalone, self-contained local application that replaces cloud meeting assistants (Otter, Fireflies, Granola) and fragile multi-server local setups (Ollama + FFmpeg + standalone scripts). All runtime processing occurs on-device with zero external network calls.

```mermaid
flowchart LR
    U["Meeting Host / Engineer"] -->|"Voice, Audio, Captions, Transcript"| UI["BriefLocal Studio UI & CLI"]
    IDE["AI IDE Agents (Claude Desktop / Cursor / Claude Code / Windsurf)"] -->|"JSON-RPC 2.0 over stdio (Read-Only)"| MCP["BriefLocal MCP Server"]
    subgraph Local["Air-Gapped Local Host (127.0.0.1 / HF_HUB_OFFLINE=1)"]
        UI --> CORE["2-Pass Grounded Engine & STT (MLX + faster-whisper)"]
        CORE --> DB["SQLite Stores (memory.db & brieflocal.db)"]
        MCP --> DB
        CORE --> EX["Vault Sync & Task Exporters (Obsidian / TODO.md / gh / Linear)"]
    end
    EX --> VAULT["Local Markdown Vault / Git Repo"]
```

### 2.2 Product Functions (High-Level)
1. Capture live microphone audio natively on macOS or ingest existing audio, `.vtt`/`.srt` captions, and plain transcripts.
2. Transcribe speech offline using INT8-quantized `faster-whisper` with Silero VAD.
3. Auto-detect host RAM, CPU, and battery state to choose a safe quantized model variant.
4. Generate structured, grounded outputs across 6 meeting workflows using a 4-stage 2-pass pipeline with deterministic anti-hallucination guardrails.
5. Index meetings into a local hybrid FTS5 + 256-dim dense vector SQLite store supporting cross-meeting Q&A, overdue action tracking, and decision reversal diffs.
6. Correct domain/repo typos using a codebase-aware glossary and link action items to workspace files.
7. Export structured briefs to Obsidian/Git Markdown vaults, `TODO.md`, GitHub Issues, or Linear tickets, and serve them read-only to AI coding agents over stdio MCP.

### 2.3 User Classes & Characteristics

| User Class | Technical Level | Primary Goals | Key Interfaces Used |
| :--- | :--- | :--- | :--- |
| **Software Engineers** | High | Turn standups/incident calls into accurate tasks, code links, and issues | CLI, MCP Server, Vault Sync, Exporter |
| **PMs / Tech Leads** | Medium | Produce executive recaps, risk radar reports, and track owners/deadlines | Studio UI, Decision History, Action Tracker |
| **Privacy / NDA Analysts** | Medium | Summarize confidential calls without any audio or text leaving the laptop | Air-Gapped Studio UI, Offline WAV Import |
| **AI Agent / IDE Users** | High | Query past meetings directly inside Claude Desktop, Cursor, or Windsurf | stdio MCP (`meeting://latest`, 10 tools) |
| **ML Engineers / Researchers** | High | Quantize models, build grounded JSONL datasets, run QLoRA & eval harness | `quantize.py`, `trainer.py`, `eval_harness.py`, Colab |

### 2.4 Operating Environment
- **Primary Target:** Apple Silicon Macs (`arm64`: M1/M2/M3/M4), 8 GB–16 GB+ Unified Memory, macOS 13+, Python 3.11/3.12, Metal GPU via MLX.
- **Secondary / Headless Target:** Linux (`x86_64`/`arm64`) and macOS/Windows environments running the zero-GUI CLI, deterministic grounding engine, SQLite memory, and MCP server (validated on GitHub Actions `ubuntu-latest`, Python 3.12).

### 2.5 Design & Implementation Constraints
- **Air-Gap Enforcement:** Runtime inference sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and `local_files_only=True`.
- **Loopback Web Binding:** The Flet web Studio binds strictly to `127.0.0.1` with `no_cdn=True` so no external CDN fonts/assets are fetched at runtime.
- **Unified Memory Budget:** Local model sizes must fit comfortably inside 8 GB/16 GB devices alongside macOS and IDE workloads (4-bit quantization is default).
- **Zero-Homebrew Audio:** macOS mic capture uses a self-contained Swift `AVAudioRecorder` helper (`mic_recorder.swift`) and built-in `/usr/bin/afconvert` rather than requiring external FFmpeg installs.
- **File Security:** Data directory `~/.brieflocal/` is chmod `0700`; SQLite databases are chmod `0600`.
- **Read-Only MCP:** No MCP tool or resource may modify, overwrite, or delete meetings or action items.

### 2.6 Assumptions & Dependencies
- Users have already downloaded or quantized at least one local LLM model and (for voice) an offline Whisper model before going offline.
- macOS users grant Microphone permission to the terminal/Python host when using live voice capture.
- GitHub Issue creation via `exporter.py` depends optionally on an authenticated `gh` CLI installed by the user.
- Fine-tuning large 7B adapters is assumed to run on optional cloud GPUs (e.g., Google Colab A100) while inference runs locally on Apple Silicon.

---

## 3. Specific Functional Requirements

### 3.1 Functional Requirements Summary Table

| ID | Requirement Title | Priority | Primary Module(s) |
| :--- | :--- | :--- | :--- |
| `FR-01` | Native macOS Mic Capture & Audio Import | High | `voice_recorder.py`, `native/mic_recorder.swift` |
| `FR-02` | Offline INT8 Whisper STT Transcription | High | `stt_engine.py` |
| `FR-03` | Caption Parsing & Drop-Folder Watcher | Medium | `watcher.py` |
| `FR-04` | Hardware Auto-Tuning & Model Registry | High | `hardware.py`, `model_registry.py` |
| `FR-05` | Quantized LLM Inference & 6 Workflow Modes | High | `llm_engine.py` |
| `FR-06` | 4-Stage 2-Pass Grounded Summarizer & Validator | Critical | `pipeline.py` |
| `FR-07` | Schema-Clean JSON Extraction & Evidence Anchoring | Critical | `structured.py` |
| `FR-08` | Cross-Meeting Hybrid RAG Memory (FTS5 + Vectors) | High | `memory.py`, `embeddings.py` |
| `FR-09` | Action-Item Tracker & Decision History Diff | High | `memory.py` |
| `FR-10` | Codebase-Aware Glossary & Entity Linking | Medium | `glossary.py` |
| `FR-11` | Obsidian/Git Vault Sync & Task Exporters | Medium | `vault.py`, `exporter.py` |
| `FR-12` | Read-Only stdio MCP Server & IDE Installer | High | `mcp_server.py`, `mcp_config.py` |
| `FR-13` | Zero-GUI CLI & Animated Apple Dark HIG Studio UI | High | `cli.py`, `ui.py`, `main.py` |
| `FR-14` | Quantization, QLoRA Fine-Tuning & Eval Harness | Medium | `quantize.py`, `trainer.py`, `eval_harness.py`, `publish_hf.py` |

### 3.2 Detailed Functional Specifications

#### `FR-01` — Native macOS Mic Capture & Audio Import
- **Actor:** Meeting Host / User
- **Input:** Live microphone audio stream or local audio file (`.wav`, `.m4a`, `.mp3`, `.aac`, `.caf`, `.flac`, `.aiff`, `.ogg`).
- **Processing:** Invokes compiled Swift `AVAudioRecorder` helper (`mic_recorder.swift`) or macOS `/usr/bin/afconvert` to normalize audio into 16 kHz mono 16-bit PCM WAV (`LEI16@16000`). Includes macOS `say` synthetic demo generator for testing without a mic.
- **Output:** Temporary 16 kHz mono WAV ready for STT; temporary recording file deleted after transcription completes.
- **Acceptance Criteria:** Recorded or imported files normalize to `16 kHz`, mono, PCM16 without Homebrew FFmpeg; temp files are removed post-run.

#### `FR-02` — Offline INT8 Whisper STT Transcription
- **Actor:** System Pipeline / User
- **Input:** 16 kHz mono WAV file.
- **Processing:** Executes `faster-whisper` (CTranslate2 INT8 quantization) with Silero VAD enabled and `local_files_only=True`.
- **Output:** Plain-text transcript with duration metadata.
- **Acceptance Criteria:** Zero network requests during transcription; silence segments skipped cleanly via VAD; errors raised gracefully if offline model weights are missing.

#### `FR-03` — Caption Ingestion & Drop-Folder Watcher
- **Actor:** User / Background Automation
- **Input:** `.vtt` or `.srt` caption files, plain transcripts, or audio files dropped into a monitored directory.
- **Processing:** Strips caption timestamps/cue indices while preserving speaker labels; tracks processed file state incrementally to prevent duplicate ingestion.
- **Output:** Normalized transcripts queued into `MeetingMemory`.
- **Acceptance Criteria:** Re-scanning an unchanged folder ingests zero duplicates; both `.vtt` and `.srt` files parse cleanly.

#### `FR-04` — Hardware Auto-Tuning & Model Registry
- **Actor:** System Startup / User
- **Input:** Host RAM, CPU count, chip architecture, power/battery state, and locally installed model catalog (built-in + custom HF entries).
- **Processing:** Calculates RAM fit for candidate quantized models (`0.5B`, `1.5B`, `3B`, `7B`, 4-bit/8-bit) and selects the optimal safe variant.
- **Output:** `HardwareProfile` recommendation and model availability status.
- **Acceptance Criteria:** Never selects a model exceeding safe host memory budget; allows explicit user override from the Studio UI or CLI `--model`.

#### `FR-05` — Quantized LLM Inference & 6 Workflow Modes
- **Actor:** User / Pipeline
- **Input:** Prompt text, selected workflow mode, variant name, `temperature`, `max_tokens`.
- **Processing:** Thread-safe MLX inference supporting 6 specialized workflows: `executive_recap`, `action_items`, `follow_up_email`, `tone_polisher`, `meeting_minutes`, and `risk_radar`. The `risk_radar` prompt enforces 8 precision rules: strict separation from action items, zero hallucinated caveats, preserved status verbs and numeric direction, surfacing operational/compliance/PTO risks, task atomicity, correct dependency direction, rejected-vs-accepted separation, and accurate before/after metric ordering.
- **Output:** Generated text response plus throughput telemetry (`tokens_per_sec`, elapsed time, peak memory).
- **Acceptance Criteria:** All 6 modes produce distinct role-appropriate outputs; `risk_radar` preserves exact cause/effect and numeric directions.

#### `FR-06` — 4-Stage 2-Pass Grounded Summarizer & Post-Generation Validator
- **Actor:** User / CLI / UI
- **Input:** Raw meeting transcript and chosen workflow mode.
- **Processing:**
  1. *Stage 1 (Segmentation):* Splits long transcripts into overlapping speaker-turn chunks preserving `Name:` prefixes.
  2. *Stage 2 (Pass 1 — Extraction):* Low-temperature extraction of per-speaker facts, blockers, decisions, action items, and explicit deadlines.
  3. *Stage 3 (Pass 2 — Synthesis & Formatting):* Merges and deduplicates records; renders clean Markdown with zero leaked Python/JSON dicts.
  4. *Stage 4 (Deterministic Grounding Check):* Validates owners against speaker list, verifies dates/times against transcript text, removes duplicate sections, and runs `format_risk_radar_output()` to deduplicate >0.75-overlap bullets and collapse empty subsections to `None noted.`
- **Output:** Grounded Markdown brief + validation diagnostics.
- **Acceptance Criteria:** Zero duplicate sections, zero raw dict strings, zero invented owners, and empty risk sections cleanly normalized.

#### `FR-07` — Schema-Clean Structured Extraction & Evidence Anchoring
- **Actor:** Pipeline / CLI / MCP
- **Input:** Meeting transcript (optionally accompanied by LLM completer).
- **Processing:** Normalizes output into canonical schema v1.0 (`summary`, `blockers`, `partial_workarounds`, `decisions`, `action_items`, `risks`, `evidence`, `grounding`). Deduplicates repeated items, attributes first-person commitments (`_FIRST_PERSON_COMMIT`) to the active speaker, lifts inline deadlines (`(by Friday)`), and verifies verbatim quotes via substring matching (`anchor_evidence()`).
- **Output:** Schema-validated JSON object.
- **Acceptance Criteria:** Every unverified quote is flagged low-confidence; JSON validates deterministically with or without LLM weights loaded.

#### `FR-08` — Cross-Meeting Hybrid RAG Memory
- **Actor:** User / MCP Agent
- **Input:** Meeting records on ingest; natural-language query or keywords at search time.
- **Processing:** Splits meeting text into overlapping 90-word chunks (`CHUNK_OVERLAP = 20`), indexes lexical tokens in SQLite FTS5 (`chunks_fts`), computes offline 256-dim dense vectors (`embed_text`) stored in `chunk_vectors`, and retrieves results in `hybrid` (RRF), `keyword`, or `semantic` modes.
- **Output:** Ranked list of `Hit` excerpts with meeting title, timestamp, score, and match type.
- **Acceptance Criteria:** Works 100% offline with no external embedding API; supports parameterized safe FTS5 queries resistant to punctuation/operators.

#### `FR-09` — Action-Item Tracker & Decision History Diff
- **Actor:** User / MCP Agent
- **Input:** Optional owner filter, `overdue_only` flag, `reference_date`, or decision `topic`.
- **Processing:** Queries normalized `action_items` rows in SQLite with ISO date overdue checks. Traces chronological decisions matching a topic and detects polarity reversals (checking explicit change markers and negative verbs before generic positive verbs).
- **Output:** Structured open/overdue task list and chronological decision diff with citations.
- **Acceptance Criteria:** Correctly separates overdue vs. upcoming items; flags genuine reversals without false positives on phrases like "Disable X for launch".

#### `FR-10` — Codebase-Aware Glossary & Entity Linking
- **Actor:** Engineer / CLI / MCP
- **Input:** Local repository path and/or custom vocabulary file (JSON/TXT).
- **Processing:** Extracts file names, git branch names, and technical acronyms; corrects close STT transcription typos in meeting text; links meeting decisions and action items back to matching workspace files.
- **Output:** Corrected transcript, correction log, and entity-to-file mapping.
- **Acceptance Criteria:** Accurately restores repo-specific terms without altering unrelated prose.

#### `FR-11` — Git/Obsidian Markdown Vault Sync & Task Exporters
- **Actor:** User / CLI
- **Input:** Target vault directory, export format (`todo`, `github`, `linear`), meeting ID(s).
- **Processing:** Writes clean YAML-frontmatter Markdown notes with `[[@Speaker]]` wiki-links and maintains a synchronized `INDEX.md`. Exports reviewed action items to `TODO.md`, GitHub Issues (`gh issue create`), or Linear-compatible payloads.
- **Output:** Synced Markdown vault directory or exported task artifacts.
- **Acceptance Criteria:** Idempotent vault sync with valid YAML frontmatter; dry-run preview available before creating external issues.

#### `FR-12` — Read-Only Local stdio MCP Server & Zero-Config Installer
- **Actor:** AI IDE / Agent User
- **Input:** JSON-RPC 2.0 requests over `stdio` (MCP `2024-11-05`) or CLI `brieflocal mcp install --client <name>`.
- **Processing:** Exposes **10 read-only tools** (`search_meetings`, `list_open_actions`, `list_action_items`, `get_decision_history`, `list_decisions`, `list_blockers`, `link_meeting_to_repo`, `get_structured_brief`, `get_meeting`, `list_meetings`), **5 static resources** (`meeting://latest`, `brieflocal://meetings`, `brieflocal://action-items`, `brieflocal://decisions`, `brieflocal://blockers`), and **2 resource templates** (`meeting://{id}`, `meeting://{id}/transcript`). Automatically registers the resolved `.venv/bin/brieflocal-mcp` binary path (without dereferencing symlinks) into Claude Desktop, Cursor, Claude Code, or Windsurf configs.
- **Output:** Structured JSON tool/resource responses over `stdout`.
- **Acceptance Criteria:** Zero mutating operations exposed; installer preserves existing client MCP entries; resolves virtualenv entrypoint safely.

#### `FR-13` — Zero-GUI Lightweight CLI & Responsive Dark HIG Studio UI
- **Actor:** End User
- **Input:** CLI subcommands (`distill`, `ingest`, `ask`, `search`, `actions`, `decisions`, `blockers`, `history`, `glossary`, `sync-vault`, `export`, `watch`, `mcp`, `status`, `ui`) or GUI interactions.
- **Processing:** CLI avoids importing Flet so headless runs remain fast and lightweight. Studio UI implements an Apple macOS Sequoia / iOS Dark HIG responsive layout (mobile/tablet/desktop) with native Flet animations (sidebar 240↔68 px glide, `AnimatedSwitcher` cross-fade, hover lift/tint, pulsing recording dot) and a 5-step interactive guide modal.
- **Output:** Formatted terminal/JSON output or interactive local Studio web/desktop app at `http://127.0.0.1:8550`.
- **Acceptance Criteria:** CLI executes cleanly without GUI libraries; UI stays responsive with no missing glyphs (`▯`).

#### `FR-14` — On-Device Quantization, QLoRA Fine-Tuning & Evaluation Harness
- **Actor:** ML Engineer / Researcher
- **Input:** Base Hugging Face model ID, quantization bit-width (4-bit/8-bit), grounded JSONL training splits (`v1` / `v2` hard negatives).
- **Processing:** Quantizes models via MLX group-64 and logs speed/RAM/disk benchmarks. Builds grounded JSONL datasets (`trainer.py`), runs QLoRA training locally or via Colab A100 notebook (`notebooks/brieflocal_colab_finetune.ipynb`), evaluates held-out scenarios (`eval_harness.py`), and publishes adapters/cards via `publish_hf.py`.
- **Output:** Quantized weights, LoRA adapter artifacts, JSON benchmark reports, and HF model card.
- **Acceptance Criteria:** Reproducible JSON metrics written to `benchmarks/`; published adapter traceable to release `v0.2.0`.

---

## 4. External Interface Requirements

### 4.1 User Interfaces
- **Studio UI (`src/brieflocal/ui.py`):** Flet web/desktop dark theme modeled on Apple Dark HIG, featuring 3-tier navigation (collapsible sidebar, workspace header, main view switcher), live mic recording indicator, workflow selector, model selector, MCP card, and interactive 5-step tutorial modal.
- **CLI (`src/brieflocal/cli.py`):** Standard POSIX `argparse` interface supporting stdin piping (`-`), `--json` output, and zero-GUI startup.

### 4.2 Hardware Interfaces
- **Audio Input:** macOS CoreAudio / AVFoundation microphone devices via `mic_recorder.swift`.
- **Compute / Acceleration:** Apple Silicon Metal GPU & Unified Memory via `mlx` / `mlx-lm`; CPU vector/SIMD acceleration for INT8 `faster-whisper` (`CTranslate2`) and NumPy/float32 embeddings.

### 4.3 Software Interfaces
- **SQLite 3 (stdlib):** WAL journaling, FTS5 virtual tables, foreign key cascades (`PRAGMA foreign_keys` / `ON DELETE CASCADE`).
- **ML Libraries:** `mlx`, `mlx-lm`, `safetensors`, `faster-whisper`, `huggingface_hub`.
- **OS Utilities:** macOS `/usr/bin/afconvert`, `/usr/bin/say` (synthetic test speech), optional `gh` CLI (GitHub Issue export).

### 4.4 Communications Interfaces
- **Local HTTP / WebSocket (UI):** Strictly bound to `127.0.0.1:8550` with `no_cdn=True`.
- **Local IPC (MCP):** JSON-RPC 2.0 over `stdin`/`stdout` (`PROTOCOL = "2024-11-05"`).
- **External Network (Runtime):** None. Downloads occur only during explicit setup/model provisioning or user-initiated `publish_hf.py` / `gh issue create`.

---

## 5. Non-Functional Requirements

| ID | Category | Specification / Target | Verification Method |
| :--- | :--- | :--- | :--- |
| `NFR-01` | **Performance** | `>= 70 tok/s` for 0.5B 4-bit MLX; `>= 8 tok/s` for 7B 4-bit MLX on MacBook Air M2 (16 GB) | Benchmark report & live run (`137.95 tok/s` & `8.89 tok/s`) |
| `NFR-02` | **Memory Efficiency** | 4-bit 0.5B peak RAM `<= 600 MB`; 7B 4-bit peak RAM `<= 6 GB` on 16 GB Apple Silicon | `benchmarks/quantization_report.json` (`416.57 MB` / `4868.89 MB`) |
| `NFR-03` | **Privacy & Air-Gap** | Zero outbound telemetry; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`; ephemeral WAV deletion | Code audit & offline runtime tests |
| `NFR-04` | **Security** | Loopback `127.0.0.1` binding, `no_cdn=True`, `~/.brieflocal/` `0700`, DB files `0600`, parameterized SQL, read-only MCP | Unit tests + `SECURITY.md` review |
| `NFR-05` | **Reliability & Grounding** | SQLite WAL durability; deterministic post-processing prevents duplicate sections, raw dict leaks & ungrounded owners | 110 automated unit/integration tests |
| `NFR-06` | **Portability** | Core engine, CLI, memory, grounding & MCP pass on macOS ARM64 and Linux `ubuntu-latest` Python 3.12 | GitHub Actions CI (`ci.yml`) |
| `NFR-07` | **Maintainability** | Modular separation (25 files under `src/`, 11 test suites); zero GUI imports in CLI/MCP path | Codebase inspection & CI smoke tests |
| `NFR-08` | **Usability** | Zero-config hardware auto-tuner, 1-command MCP installer, and built-in 5-step interactive Studio tutorial | UI smoke test + visual inspection |
| `NFR-09` | **Legal & Consent** | Recording consent guidance, model-agnostic AI verification disclaimer, Apache-2.0 license compliance | `PRIVACY.md`, `TERMS.md`, `THIRD_PARTY_NOTICES.md` |
| `NFR-10` | **Auditability** | Verbatim evidence anchoring on structured claims; reproducible JSON reports in `benchmarks/` | `structured.py` tests & benchmark JSONs |

---

## 6. Feasibility Study

| Dimension | Assessment | Verdict |
| :--- | :--- | :--- |
| **Technical** | Proven on Apple MacBook Air M2 (16 GB): 4-bit MLX hits `137.95 tok/s` (`0.5B`) and `8.89 tok/s` (`7B`); Swift `AVAudioRecorder` + `afconvert` eliminate Homebrew dependencies; SQLite FTS5 + 256-dim dense vectors run sub-second offline with stdlib + minimal packages. | **Highly Feasible** |
| **Economic** | Eliminates recurring cloud SaaS subscriptions (`$17–$30/month/user`) and API token fees. Training leverages free/low-cost Colab GPU minutes (`68.76s` v1 + `41.46s` v2 on A100). Open-source Apache-2.0 maximizes adoption and portfolio impact. | **Highly Feasible** |
| **Operational** | Zero external daemon setup (no Ollama/Docker/Postgres). Single-command CLI, one-command IDE MCP installation, auto-tuned model selection, and interactive tutorial reduce onboarding friction to minutes. | **Feasible** |
| **Legal & Ethical** | All audio/transcripts remain local (`0600` perms), honoring NDA/enterprise confidentiality and GDPR/DPDP data minimization. Disclaimers explicitly advise recording consent and human verification of AI outputs. | **Feasible** |
