# Software Design Document (SDD) — BriefLocal

**Standard Reference:** IEEE Std 1016-2009 (Software Design Descriptions)

---

## Document Control

| Field | Value |
| :--- | :--- |
| **Document ID** | `SE-02` |
| **Version** | 1.0 |
| **Date** | December 2026 |
| **Author** | Kartik Pathak (Ascent), LJ Polytechnic (LJ University), Ahmedabad, India |
| **Baseline** | BriefLocal Release `v0.2.0` (`main` @ `57ffd6d`, `10,254` source LOC, `25` files) |
| **Related Docs** | [INDEX.md](INDEX.md) · [SRS.md](SRS.md) · [TEST_PLAN.md](TEST_PLAN.md) |

---

## 1. Architecture Overview & Design Goals

BriefLocal uses a **strictly layered, offline-first modular architecture** designed around four core principles:
1. **Zero-GUI Core Isolation:** CLI (`cli.py`) and MCP (`mcp_server.py`) never import Flet, keeping headless invocation fast and portable across macOS and Linux.
2. **Deterministic Guardrails Around Probabilistic LLMs:** Small quantized models (`0.5B`–`7B`) are wrapped in a 4-stage 2-pass pipeline (`pipeline.py`) and schema-normalized JSON extractor (`structured.py`) so outputs remain accurate and reproducible.
3. **Apple Silicon Unified-Memory Discipline:** CPU runs INT8 `faster-whisper` and SQLite/vector search; Metal GPU runs MLX 4-bit/8-bit LLM decoding; `hardware.py` prevents OOM crashes on 8 GB/16 GB Macs.
4. **Air-Gapped Local Persistence:** Every meeting, chunk, embedding, action item, and setting lives in POSIX-protected SQLite WAL databases under `~/.brieflocal/` (`0700`/`0600`).

### 1.1 Four-Layer System Architecture

```mermaid
flowchart TD
    subgraph L1["Layer 1: Presentation & Interface Layer"]
        UI["ui.py (Apple Dark HIG Flet Studio)"]
        CLI["cli.py (Zero-GUI argparse CLI)"]
        MCP["mcp_server.py (Read-Only JSON-RPC stdio)"]
    end

    subgraph L2["Layer 2: Orchestration & Intelligence Layer"]
        PIPE["pipeline.py (4-Stage 2-Pass Validator)"]
        LLM["llm_engine.py (Thread-Safe MLX Workflows)"]
        STRUCT["structured.py (Schema v1.0 & Evidence Anchor)"]
        GLOS["glossary.py (Repo Typo Fix & Entity Linker)"]
        WATCH["watcher.py (VTT/SRT Parser & Folder Watch)"]
    end

    subgraph L3["Layer 3: Platform & ML Runtime Layer"]
        VOICE["voice_recorder.py + mic_recorder.swift"]
        STT["stt_engine.py (INT8 faster-whisper + VAD)"]
        HW["hardware.py & model_registry.py"]
        EMB["embeddings.py (256-dim Offline Vectors)"]
        ML["quantize.py / trainer.py / eval_harness.py"]
    end

    subgraph L4["Layer 4: Persistence & External Integration Layer"]
        MEM["memory.py (SQLite WAL + FTS5 + RRF)"]
        STORE["storage.py (brieflocal.db Preferences & Briefs)"]
        VAULT["vault.py (Obsidian/Git Markdown Sync)"]
        EXP["exporter.py (TODO.md / gh / Linear)"]
        MCPC["mcp_config.py (IDE Config Installer)"]
        HF["publish_hf.py (HF Hub Uploader & Card)"]
    end

    UI --> PIPE
    UI --> VOICE
    UI --> MEM
    UI --> STORE
    CLI --> PIPE
    CLI --> STRUCT
    CLI --> WATCH
    CLI --> VAULT
    CLI --> EXP
    CLI --> MCPC
    MCP --> MEM
    MCP --> GLOS
    MCP --> STRUCT
    WATCH --> STT
    WATCH --> GLOS
    VOICE --> STT
    PIPE --> LLM
    PIPE --> STRUCT
    LLM --> HW
    MEM --> EMB
    ML --> HW
    ML --> HF
```

---

## 2. Data Flow Diagrams (DFD)

### 2.1 DFD Level 0 — Context Diagram

```mermaid
flowchart LR
    HOST["Meeting Host / Engineer"] -->|"Live Audio, Files, Transcripts, Queries"| SYS["0.0 BriefLocal System (Local Offline Host)"]
    SYS -->|"Grounded Briefs, Action Lists, Decision Diffs"| HOST
    IDE["AI IDE Agents (Claude / Cursor / Windsurf)"] -->|"MCP Read-Only Requests (stdio)"| SYS
    SYS -->|"Structured JSON, Citations, Transcripts"| IDE
    SYS -->|"Markdown Notes & Task Payloads"| EXT["Local Vault / Git Repo / TODO.md / gh CLI"]
    ML["ML Engineer / Colab A100"] -->|"Base Weights & QLoRA Adapters"| SYS
    SYS -->|"Quantized Benchmarks & Model Card"| ML
```

### 2.2 DFD Level 1 — Core Processing Flows

```mermaid
flowchart TD
    SRC["Audio / Mic / VTT / SRT / Text"] --> P1["1.0 Audio & Caption Ingestion"]
    P1 -->|"16kHz Mono WAV"| P2["2.0 Offline INT8 Whisper STT"]
    P1 -->|"Raw Text / Captions"| P3["3.0 Glossary Typo Correction"]
    P2 -->|"Transcript"| P3
    REPO["Local Repo / Vocab File"] -->|"Terms & Symbols"| P3
    P3 -->|"Cleaned Transcript"| P4["4.0 Two-Pass Grounded Summarizer"]
    HW["Hardware Auto-Tuner & Model Registry"] -->|"Selected 4-bit/8-bit Variant"| P4
    P4 -->|"Pass 1 Facts + Pass 2 Draft"| P5["5.0 Deterministic Validator & Structuring"]
    P5 -->|"Brief + Schema v1.0 JSON"| D1[("D1: memory.db (Meetings, FTS5, Vectors, Actions)")]
    P5 -->|"History & UI State"| D2[("D2: brieflocal.db (Briefs, Settings)")]
    D1 --> P6["6.0 Hybrid RRF Search & Decision Diff"]
    Q["User / MCP Query"] --> P6
    P6 -->|"Cited Excerpts & Reversals"| OUT["UI / CLI / MCP Clients"]
    D1 --> P7["7.0 Vault Sync & Task Exporters"]
    P7 -->|"YAML MD / TODO.md / gh"| DST["Obsidian Vault / Issue Trackers"]
```

---

## 3. UML Behavioral & Structural Diagrams

### 3.1 Use Case Diagram

```mermaid
flowchart LR
    subgraph Actors
        A1["Meeting Host / Engineer"]
        A2["AI IDE Agent (MCP Client)"]
        A3["ML Engineer"]
    end

    subgraph System["BriefLocal System Boundary"]
        UC1(("Record / Import Audio"))
        UC2(("Transcribe Offline (Whisper)"))
        UC3(("Generate Grounded Brief"))
        UC4(("Search Past Meetings (Hybrid RAG)"))
        UC5(("Track Actions & Overdue Tasks"))
        UC6(("Inspect Decision History Diff"))
        UC7(("Link Terms to Codebase Repo"))
        UC8(("Sync Vault & Export Tasks"))
        UC9(("Configure Auto-Tuned Models"))
        UC10(("Query via Read-Only MCP"))
        UC11(("Quantize & Fine-Tune QLoRA"))
    end

    A1 --> UC1
    A1 --> UC2
    A1 --> UC3
    A1 --> UC4
    A1 --> UC5
    A1 --> UC6
    A1 --> UC7
    A1 --> UC8
    A1 --> UC9
    A2 --> UC10
    UC10 -.->|"includes"| UC4
    UC10 -.->|"includes"| UC5
    UC10 -.->|"includes"| UC6
    A3 --> UC11
```

### 3.2 Class Diagram (Core Domain & Services)

```mermaid
classDiagram
    class Meeting {
        +int id
        +str title
        +str created_at
        +str transcript
        +str brief
        +dict structured
        +float audio_seconds
    }
    class Hit {
        +int meeting_id
        +str title
        +str created_at
        +str text
        +float score
        +str match_type
    }
    class Answer {
        +str question
        +str text
        +list~Hit~ sources
        +str backend
    }
    class MeetingMemory {
        +Path db_path
        +add_meeting(title, transcript, brief, structured) int
        +search(query, limit, mode) list~Hit~
        +ask(question, completer) Answer
        +list_action_items(owner, overdue_only) list~dict~
        +get_decision_history(topic, limit) dict
    }
    class BriefLocalStore {
        +Path db_path
        +save_brief(title, mode_id, source, output) int
        +list_briefs(limit) list~dict~
        +get_flag(key, default) bool
        +set_flag(key, value) None
    }
    class LocalLLMEngine {
        +available_variants() list~str~
        +complete(prompt, variant, max_tokens, temperature) str
        +run_workflow(mode_id, transcript) dict
    }
    class HardwareProfile {
        +str arch
        +float total_ram_gb
        +int cpu_count
        +bool on_battery
        +tune(variants) Recommendation
    }
    class Pipeline {
        +chunk_transcript(text) list~str~
        +run_two_pass(transcript, mode_id) dict
        +validate_grounding(draft, transcript) dict
        +format_risk_radar_output(text, action_items) str
    }
    class MCPServer {
        +str PROTOCOL
        +list TOOLS
        +list RESOURCES
        +call_tool(mem, name, args) str
        +read_resource(mem, uri) str
    }

    MeetingMemory "1" *-- "0..*" Meeting : stores
    MeetingMemory ..> Hit : returns
    MeetingMemory ..> Answer : returns
    Answer "1" o-- "0..*" Hit : cites
    Pipeline ..> LocalLLMEngine : invokes
    LocalLLMEngine ..> HardwareProfile : tuned by
    MCPServer --> MeetingMemory : reads
```

### 3.3 Sequence Diagram 1 — Voice Recording to Grounded SQLite Memory

```mermaid
sequenceDiagram
    actor User
    participant UI as "Studio UI (ui.py)"
    participant Voice as "voice_recorder.py + mic_recorder.swift"
    participant STT as "stt_engine.py (Whisper INT8)"
    participant Pipe as "pipeline.py (2-Pass Validator)"
    participant LLM as "llm_engine.py (MLX 4-bit)"
    participant DB as "memory.py (SQLite WAL)"

    User->>UI: Click Record & Speak
    UI->>Voice: start_recording()
    Voice-->>UI: 16kHz Mono PCM16 WAV (temp)
    UI->>STT: transcribe(wav_path, local_files_only=True)
    STT-->>UI: Transcript + audio_seconds
    UI->>Voice: delete temp WAV file
    UI->>Pipe: run_two_pass(transcript, mode_id)
    Pipe->>LLM: Pass 1 (low temp fact & action extraction)
    LLM-->>Pipe: Structured candidate records
    Pipe->>LLM: Pass 2 (deduplicated brief rendering)
    LLM-->>Pipe: Draft Markdown brief
    Pipe->>Pipe: Grounding check + format_risk_radar_output()
    Pipe-->>UI: Verified brief + structured v1.0 JSON
    UI->>DB: add_meeting(title, transcript, brief, structured)
    DB->>DB: Insert chunks + FTS5 + 256-dim vectors + actions
    DB-->>UI: meeting_id
    UI-->>User: Render brief & diagnostics
```

### 3.4 Sequence Diagram 2 — IDE Agent Query via Read-Only MCP

```mermaid
sequenceDiagram
    actor Agent as "IDE Agent (Claude / Cursor)"
    participant MCP as "mcp_server.py (stdio JSON-RPC)"
    participant MEM as "memory.py (SQLite WAL)"
    participant FTS as "chunks_fts (BM25)"
    participant VEC as "chunk_vectors (256-dim)"

    Agent->>MCP: tools/call search_meetings(query, mode="hybrid")
    MCP->>MEM: search(query, limit=5, mode="hybrid")
    par Lexical Retrieval
        MEM->>FTS: MATCH safe OR-query
        FTS-->>MEM: Ranked BM25 chunk IDs
    and Semantic Retrieval
        MEM->>VEC: Cosine similarity vs embed_text(query)
        VEC-->>MEM: Ranked dense chunk IDs
    end
    MEM->>MEM: Reciprocal Rank Fusion (RRF) merge
    MEM-->>MCP: Top Hit objects with scores
    MCP-->>Agent: JSON-RPC result (read-only excerpts)
```

### 3.5 State Diagram — Meeting & Processing Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Recording : Start Mic Capture
    Idle --> Importing : Drop Audio / VTT / SRT / Text
    Recording --> Transcribing : Stop Recording
    Importing --> Transcribing : Audio File Normalized
    Importing --> GlossaryFix : Caption / Text Ready
    Transcribing --> GlossaryFix : Whisper INT8 Complete (Temp WAV Deleted)
    Transcribing --> Error : Missing Offline Model / Mic Denied
    GlossaryFix --> ExtractingPass1 : Repo Typos Normalized
    ExtractingPass1 --> RenderingPass2 : Facts & Deadlines Extracted
    RenderingPass2 --> Validating : Draft Rendered
    Validating --> Indexed : Grounding & Dedup Passed
    Indexed --> Exported : Vault Sync / TODO.md / gh Export
    Error --> Idle : Reset / Show Troubleshooting
    Exported --> Idle
    Indexed --> Idle
```

---

## 4. Database Design

### 4.1 Entity-Relationship (ER) Diagram

Both databases reside under `~/.brieflocal/` (`chmod 0700`) with file permissions `chmod 0600` and `PRAGMA journal_mode=WAL`.

```mermaid
erDiagram
    MEETINGS ||--o{ CHUNKS : "contains"
    MEETINGS ||--o{ ACTION_ITEMS : "generates"
    CHUNKS ||--|| CHUNK_VECTORS : "embedded_as"
    CHUNKS ||--|| CHUNKS_FTS : "indexed_by"

    MEETINGS {
        INTEGER id PK
        TEXT title
        TEXT created_at
        TEXT transcript
        TEXT brief
        TEXT structured
        REAL audio_seconds
    }
    CHUNKS {
        INTEGER id PK
        INTEGER meeting_id FK
        INTEGER idx
        TEXT text
    }
    CHUNKS_FTS {
        INTEGER rowid PK
        TEXT text
    }
    CHUNK_VECTORS {
        INTEGER chunk_id PK
        INTEGER dim
        BLOB vec
    }
    ACTION_ITEMS {
        INTEGER id PK
        INTEGER meeting_id FK
        TEXT owner
        TEXT task
        TEXT due
        INTEGER done
    }
    BRIEFS {
        INTEGER id PK
        TEXT title
        TEXT mode_id
        TEXT source_text
        TEXT output_text
        INTEGER quant_bits
        REAL tokens_per_sec
        TEXT created_at
    }
    DAILY_USAGE {
        TEXT usage_date PK
        INTEGER run_count
    }
    SETTINGS {
        TEXT key PK
        TEXT value
    }
```

### 4.2 Complete Data Dictionary

#### Database A: `~/.brieflocal/memory.db` (`MeetingMemory`)

| Table | Column | Type | Constraints / Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `meetings` | `id` | `INTEGER` | `PK AUTOINCREMENT` | Unique meeting identifier |
| `meetings` | `title` | `TEXT` | `NOT NULL` | Display title of the meeting |
| `meetings` | `created_at` | `TEXT` | `NOT NULL` | UTC timestamp (`YYYY-MM-DD HH:MM`) |
| `meetings` | `transcript` | `TEXT` | `NOT NULL` | Full normalized meeting transcript |
| `meetings` | `brief` | `TEXT` | `NOT NULL DEFAULT ''` | Rendered grounded Markdown brief |
| `meetings` | `structured` | `TEXT` | `NOT NULL DEFAULT '{}'` | Serialized canonical JSON schema v1.0 |
| `meetings` | `audio_seconds` | `REAL` | `NOT NULL DEFAULT 0` | Source recording duration in seconds |
| `chunks` | `id` | `INTEGER` | `PK AUTOINCREMENT` | Unique chunk ID |
| `chunks` | `meeting_id` | `INTEGER` | `NOT NULL FK -> meetings.id ON DELETE CASCADE` | Parent meeting reference |
| `chunks` | `idx` | `INTEGER` | `NOT NULL` | Zero-based sequential chunk index |
| `chunks` | `text` | `TEXT` | `NOT NULL` | Overlapping 90-word excerpt (`overlap=20`) |
| `chunks_fts` | `text` | `FTS5` | `content='chunks', content_rowid='id'` | Virtual BM25 full-text index over chunks |
| `chunk_vectors` | `chunk_id` | `INTEGER` | `PK FK -> chunks.id ON DELETE CASCADE` | Linked chunk identifier |
| `chunk_vectors` | `dim` | `INTEGER` | `NOT NULL` | Embedding dimensionality (`256`) |
| `chunk_vectors` | `vec` | `BLOB` | `NOT NULL` | Packed float32 normalized dense vector |
| `action_items` | `id` | `INTEGER` | `PK AUTOINCREMENT` | Unique action item ID |
| `action_items` | `meeting_id` | `INTEGER` | `NOT NULL FK -> meetings.id ON DELETE CASCADE` | Source meeting reference |
| `action_items` | `owner` | `TEXT` | `NOT NULL DEFAULT ''` | Normalized assignee name |
| `action_items` | `task` | `TEXT` | `NOT NULL` | Concrete deliverable description |
| `action_items` | `due` | `TEXT` | `NOT NULL DEFAULT ''` | ISO date or explicit deadline string |
| `action_items` | `done` | `INTEGER` | `NOT NULL DEFAULT 0` | Completion flag (`0`=open, `1`=done) |

#### Database B: `~/.brieflocal/brieflocal.db` (`BriefLocalStore`)

| Table | Column | Type | Constraints / Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `briefs` | `id` | `INTEGER` | `PK AUTOINCREMENT` | Unique saved Studio brief ID |
| `briefs` | `title` | `TEXT` | `NOT NULL` | Brief title |
| `briefs` | `mode_id` | `TEXT` | `NOT NULL` | Workflow mode (`executive_recap`, `risk_radar`, etc.) |
| `briefs` | `source_text` | `TEXT` | `NOT NULL` | Original input transcript |
| `briefs` | `output_text` | `TEXT` | `NOT NULL` | Grounded generated output |
| `briefs` | `quant_bits` | `INTEGER` | `NOT NULL DEFAULT 4` | Quantization width used (`4` or `8`) |
| `briefs` | `tokens_per_sec` | `REAL` | `NOT NULL DEFAULT 0.0` | Measured decoding speed |
| `briefs` | `created_at` | `TEXT` | `NOT NULL` | UTC timestamp (`YYYY-MM-DD HH:MM UTC`) |
| `daily_usage` | `usage_date` | `TEXT` | `PK` | ISO calendar date (`YYYY-MM-DD`) |
| `daily_usage` | `run_count` | `INTEGER` | `NOT NULL DEFAULT 0` | Local usage counter (no paywall gating) |
| `settings` | `key` | `TEXT` | `PK` | Preference / feature flag key |
| `settings` | `value` | `TEXT` | `NOT NULL` | Stored preference string value |

---

## 5. Module-by-Module Design Specification

Exact inventory of all **25 source files** (`10,254 LOC`) under `src/`:

| File | LOC | Responsibility | Key Components / Notes |
| :--- | :---: | :--- | :--- |
| `src/main.py` | 14 | Loopback launcher | Binds Flet web server to `127.0.0.1` with `no_cdn=True` |
| `src/brieflocal/__init__.py` | 3 | Package metadata | Exports version/package marker |
| `src/brieflocal/cli.py` | 663 | Zero-GUI CLI | 17 subcommands/actions (`distill`, `ingest`, `ask`, `search`, `actions`, `decisions`, `blockers`, `history`, `glossary`, `sync-vault`, `export`, `watch`, `mcp` [`serve`/`install`], `status`, `ui`) |
| `src/brieflocal/embeddings.py` | 102 | Offline dense vectors | 256-dim deterministic embeddings, pack/unpack float32, cosine similarity |
| `src/brieflocal/eval_harness.py` | 255 | Evaluation harness | Held-out 2-pass benchmark runner across Base / v1 / v2 adapters |
| `src/brieflocal/exporter.py` | 159 | Task exporter | Exports action items to `TODO.md`, GitHub Issues (`gh`), Linear payloads |
| `src/brieflocal/glossary.py` | 272 | Codebase glossary | Repo file/branch/acronym scan, STT typo fixer, entity linker |
| `src/brieflocal/hardware.py` | 135 | Auto-tuner | Detects arch, RAM, CPU, battery; selects safe quantized variant |
| `src/brieflocal/llm_engine.py` | 542 | MLX LLM engine | Thread-safe decoding + 6 workflow prompts (`risk_radar` hardened) |
| `src/brieflocal/mcp_config.py` | 135 | MCP installer | Registers `.venv/bin/brieflocal-mcp` safely without dereferencing symlinks |
| `src/brieflocal/mcp_server.py` | 398 | Read-only MCP server | Protocol `2024-11-05`, 10 tools, 5 static resources, 2 templates |
| `src/brieflocal/memory.py` | 549 | Cross-meeting RAG | SQLite WAL, FTS5 BM25, 256-dim RRF search, overdue actions, decision diffs |
| `src/brieflocal/model_registry.py` | 278 | Model catalog | Built-in + custom HF model entries & RAM fit validation |
| `src/brieflocal/native/mic_recorder.swift` | 83 | Native mic capture | Zero-Homebrew Swift `AVAudioRecorder` 16 kHz mono WAV recorder |
| `src/brieflocal/pipeline.py` | 854 | 2-pass pipeline | Turn chunking, extraction, dedup, grounding checks, `format_risk_radar_output` |
| `src/brieflocal/publish_hf.py` | 143 | HF Hub publisher | Uploads LoRA adapter weights & generates YAML model card |
| `src/brieflocal/quantize.py` | 334 | Model quantizer | MLX group-64 4-bit/8-bit conversion & speed/RAM benchmarking |
| `src/brieflocal/storage.py` | 338 | Studio persistence | `BriefLocalStore` (`brieflocal.db`, `0600`, model-agnostic AI disclaimer) |
| `src/brieflocal/structured.py` | 615 | Schema extraction | Schema v1.0, dedup, first-person speaker heuristic, `anchor_evidence()` |
| `src/brieflocal/stt_engine.py` | 133 | Offline Whisper STT | INT8 CTranslate2 `faster-whisper`, Silero VAD, `local_files_only=True` |
| `src/brieflocal/trainer.py` | 665 | QLoRA trainer | Grounded JSONL dataset builder (v1/v2) & MLX LoRA training loop |
| `src/brieflocal/ui.py` | 3,008 | Studio UI | Apple Dark HIG responsive 3-tier UI, animations, 5-step tutorial modal |
| `src/brieflocal/vault.py` | 134 | Vault sync | YAML-frontmatter Markdown notes, `INDEX.md`, `[[@Speaker]]` wiki-links |
| `src/brieflocal/voice_recorder.py` | 207 | Audio bridge | CoreAudio mic orchestration, `afconvert` normalization, `say` demo helper |
| `src/brieflocal/watcher.py` | 235 | Ingestion watcher | `.vtt`/`.srt` caption parser & incremental drop-folder monitor |

---

## 6. Security & Privacy Design Controls

1. **Air-Gap Flags:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, and `local_files_only=True` enforced before model load.
2. **Loopback & Zero-CDN UI:** Flet binds exclusively to `127.0.0.1` with `no_cdn=True`, eliminating LAN exposure and remote font/script beacons.
3. **POSIX Least-Privilege ACLs:** `~/.brieflocal/` is created with mode `0700`; both SQLite DBs are restricted to mode `0600`.
4. **Parameterized Queries & Safe FTS5:** Every SQL statement uses bound `?` parameters; `fts_query()` strips operators/punctuation and quotes tokens safely.
5. **Read-Only MCP Boundary:** No write/update/delete tools exist in `mcp_server.py`.
6. **Ephemeral Audio:** Temporary microphone WAV files are removed immediately after transcription completes.
