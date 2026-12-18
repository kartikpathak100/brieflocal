# Software Test Plan, Verification Report & RTM — BriefLocal

**Standard Reference:** IEEE Std 829-2008 (Software and System Test Documentation)

---

## Document Control

| Field | Value |
| :--- | :--- |
| **Document ID** | `SE-03` |
| **Version** | 1.0 |
| **Date** | December 2026 |
| **Author** | Kartik Pathak (Ascent), LJ Polytechnic (LJ University), Ahmedabad, India |
| **Baseline** | BriefLocal Release `v0.2.0` (`main` @ `57ffd6d`) |
| **Test Outcome** | **110 / 110 PASSED** locally (Apple M2) · **108 PASSED, 2 HW-only deselected** on GitHub Actions CI |
| **Related Docs** | [INDEX.md](INDEX.md) · [SRS.md](SRS.md) · [SDD.md](SDD.md) |

---

## 1. Test Objectives & Strategy

This test plan validates BriefLocal across functional correctness, anti-hallucination grounding accuracy, memory safety on Apple Silicon, read-only MCP protocol compliance, UI responsiveness, and regression stability in CI.

### 1.1 Test Levels
1. **Unit Testing:** Isolated verification of embeddings, schema extraction, FTS5 query sanitization, glossary matching, hardware tuning, storage ACLs, and `format_risk_radar_output()` deduplication.
2. **Integration Testing:** End-to-end flows spanning `pipeline.py` → `structured.py` → `memory.py` → `mcp_server.py`, plus `cli.py` subprocess/command verification and vault/exporter output generation.
3. **Hardware-in-the-Loop (HIL) Verification:** Apple Silicon Metal GPU inference (`test_live_quantized_4bit_mlx_inference`) and macOS `/usr/bin/say` → INT8 `faster-whisper` STT (`test_local_spoken_wav_to_int8_whisper_stt`).
4. **UI Smoke & Visual Inspection:** Programmatic Flet control verification (`test_ui_smoke.py`) including tutorial/animation wiring, paired with live browser visual checks against the running loopback server (`127.0.0.1:8550`).
5. **Model Quantization & Fine-Tuning Evaluation:** Reproducible JSON benchmark reports under `benchmarks/` and held-out QLoRA evaluation via `eval_harness.py`.
6. **Continuous Integration (CI):** Automated pytest execution on every push/PR via `.github/workflows/ci.yml` (`ubuntu-latest`, Python 3.12).

---

## 2. Test Environments & Entry/Exit Criteria

| Environment | Hardware / OS | Runtime | Tests Executed |
| :--- | :--- | :--- | :--- |
| **Local Primary (Dev/HIL)** | MacBook Air M2 (13-in, 16 GB Unified RAM, 512 GB SSD), macOS ARM64 | Python 3.12, MLX Metal, CTranslate2 INT8 | **110 / 110** (incl. 2 HW-only tests) |
| **GitHub Actions CI** | `ubuntu-latest` virtual runner (x86_64) | Python 3.12, `PYTHONPATH=src` | **108 passed**, 2 HW-only deselected |

- **Entry Criteria:** Clean working tree or PR branch, dependencies installed from `pyproject.toml`, test fixtures present.
- **Exit Criteria:** 100% pass rate on deterministic CI suite (0 failures, 0 regressions), both HIL tests green on Apple Silicon, and zero unresolved critical/high defects.

---

## 3. Test Suite Inventory (`tests/` — 2,604 LOC, 11 Modules, 110 Collected Tests)

*Note: Pytest collects **110 tests** across 72 top-level `test_*` functions due to parametrized test cases.*

| Test Module | LOC | Top-Level Functions | Primary Coverage |
| :--- | :---: | :---: | :--- |
| `tests/test_cli_and_mcp.py` | 300 | 5 | CLI subcommands, `mcp_config.py` symlink-safe install, MCP JSON-RPC tools & resources |
| `tests/test_edge_cases.py` | 718 | 20 | Empty/malformed transcripts, FTS5 injection chars, speaker drift, missing weights, boundaries |
| `tests/test_llm_engine.py` | 51 | 2 | Workflow mode registry, live quantized 4-bit MLX inference *(HW-only)* |
| `tests/test_model_registry.py` | 114 | 4 | Built-in/custom HF catalog, RAM fit checks, offline variant resolution |
| `tests/test_pipeline.py` | 542 | 18 | 2-pass extractor, deterministic grounding checks, dedup, `format_risk_radar_output()` guardrails |
| `tests/test_quantize.py` | 29 | 1 | Quantizer configuration and benchmark schema validation |
| `tests/test_storage.py` | 76 | 3 | SQLite brief CRUD, flags/settings persistence, `0600` file permissions |
| `tests/test_training_and_eval.py` | 196 | 7 | Grounded JSONL dataset builder, LoRA config, eval harness metrics, HF card generation |
| `tests/test_ui_smoke.py` | 111 | 2 | Responsive HIG Studio mount, interactive tutorial modal & native animation hooks |
| `tests/test_v2_features.py` | 176 | 6 | Hardware auto-tuner, local spoken WAV → INT8 Whisper STT *(HW-only)*, memory search |
| `tests/test_v3_developer_workflows.py` | 291 | 4 | 256-dim RRF hybrid search, overdue actions, decision reversal diff, glossary, vault sync, exporter, `.vtt`/`.srt` watcher |

---

## 4. Detailed Test Case Matrix (`TC-01` – `TC-24`)

| TC ID | Req ID(s) | Module | Test Scenario / Input | Expected Result | Automated Test File | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `TC-01` | `FR-01` | `voice_recorder.py` | Verify macOS WAV normalization args & temp cleanup path | Outputs 16 kHz mono PCM16 WAV spec; cleans up temp file | `test_v2_features.py` | PASS |
| `TC-02` | `FR-02` | `stt_engine.py` | Synthesize speech via `/usr/bin/say` and transcribe offline with INT8 Whisper | Non-empty accurate transcript with `local_files_only=True` | `test_v2_features.py` *(HIL)* | PASS |
| `TC-03` | `FR-03` | `watcher.py` | Parse `.vtt` and `.srt` caption files and re-scan drop folder | Strips timestamps, preserves speakers; zero duplicate re-ingest | `test_v3_developer_workflows.py` | PASS |
| `TC-04` | `FR-04` | `hardware.py` | Auto-tune model variant across 8 GB / 16 GB / battery profiles | Selects variant fitting RAM ceiling without OOM risk | `test_v2_features.py` | PASS |
| `TC-05` | `FR-04` | `model_registry.py` | Register custom HF model entry and check RAM fit | Catalog returns entry with accurate memory recommendation | `test_model_registry.py` | PASS |
| `TC-06` | `FR-05` | `llm_engine.py` | Load & decode 4-bit MLX quantized model on Apple Silicon Metal | Produces coherent output + valid `tokens_per_sec` | `test_llm_engine.py` *(HIL)* | PASS |
| `TC-07` | `FR-05` | `llm_engine.py` | Inspect all 6 workflow modes incl. 8-rule `risk_radar` prompt | Distinct structured prompts; enforces dep direction & metric order | `test_llm_engine.py`, `test_pipeline.py` | PASS |
| `TC-08` | `FR-06` | `pipeline.py` | Run 2-pass extraction + rendering on multi-speaker transcript | Produces TL;DR, Root Blocker, Decisions, Action Items cleanly | `test_pipeline.py` | PASS |
| `TC-09` | `FR-06` | `pipeline.py` | Feed draft with leaked Python dicts & duplicate sections | Zero raw dict strings; zero duplicate section blocks | `test_pipeline.py`, `test_edge_cases.py` | PASS |
| `TC-10` | `FR-06` | `pipeline.py` | Run `format_risk_radar_output()` with overlapping action items & empty subsections | Drops `>0.75` token-overlap bullets; emits single `None noted.` | `test_pipeline.py` | PASS |
| `TC-11` | `FR-07` | `structured.py` | Extract schema v1.0 JSON with first-person speaker commitments & inline `(by Friday)` | Assigns correct speaker, lifts `due` cleanly, deduplicates repeats | `test_cli_and_mcp.py` | PASS |
| `TC-12` | `FR-07`, `NFR-10` | `structured.py` | Run `anchor_evidence()` with genuine vs. hallucinated quotes | Verbatim quote passes; unmatched quote flagged low-confidence | `test_v3_developer_workflows.py` | PASS |
| `TC-13` | `FR-08` | `memory.py`, `embeddings.py` | Index meetings and search in `keyword`, `semantic`, and `hybrid` (RRF) modes | Returns ranked `Hit` records offline with valid match types | `test_v3_developer_workflows.py` | PASS |
| `TC-14` | `FR-08`, `NFR-04` | `memory.py` | Pass punctuation/operator strings (quotes, `AND/OR/*`) into `fts_query()` | Sanitizes safely; zero SQL/FTS5 syntax errors | `test_edge_cases.py` | PASS |
| `TC-15` | `FR-09` | `memory.py` | Filter open actions by `owner` and `overdue_only=True` | Returns only matching open overdue rows | `test_v3_developer_workflows.py` | PASS |
| `TC-16` | `FR-09` | `memory.py` | Query `get_decision_history()` on reversed topic vs. `"Disable X for launch"` | Detects real reversal; avoids false positive on negative launch phrase | `test_v3_developer_workflows.py` | PASS |
| `TC-17` | `FR-10` | `glossary.py` | Build repo glossary, fix STT typos, link action items to repo files | Restores domain acronyms; links accurate file paths | `test_v3_developer_workflows.py` | PASS |
| `TC-18` | `FR-11` | `vault.py`, `exporter.py` | Sync Markdown vault (`INDEX.md`, YAML frontmatter, `[[@Speaker]]`) & export `TODO.md` | Writes valid frontmatter notes & unchecked task checklist | `test_v3_developer_workflows.py` | PASS |
| `TC-19` | `FR-12` | `mcp_server.py` | Call all 10 read-only MCP tools & read `meeting://latest` / `meeting://{id}/transcript` | Valid JSON-RPC 2.0 responses; zero mutating tools exposed | `test_cli_and_mcp.py`, `test_v3_developer_workflows.py` | PASS |
| `TC-20` | `FR-12` | `mcp_config.py` | Install MCP entry into client JSON with existing servers & symlinked venv Python | Preserves existing servers; resolves `.venv/bin/brieflocal-mcp` | `test_cli_and_mcp.py` | PASS |
| `TC-21` | `FR-13` | `cli.py` | Execute headless CLI commands (`distill`, `search`, `actions`, `history`, `status`) | Runs cleanly with zero Flet/GUI imports | `test_cli_and_mcp.py` | PASS |
| `TC-22` | `FR-13`, `NFR-08` | `ui.py` | Mount Studio UI, toggle collapsible sidebar, open 5-step tutorial modal | Zero errors; native animation containers & tutorial steps present | `test_ui_smoke.py` | PASS |
| `TC-23` | `FR-14` | `quantize.py`, `trainer.py`, `eval_harness.py`, `publish_hf.py` | Validate dataset splitting, quantize config, eval scoring & YAML model card | Reproducible JSON outputs & valid Hugging Face card frontmatter | `test_quantize.py`, `test_training_and_eval.py` | PASS |
| `TC-24` | `NFR-03`, `NFR-04` | `storage.py` | Create local SQLite store & verify permissions/persistence | Creates DB at `0600`, WAL enabled, CRUD accurate | `test_storage.py` | PASS |

---

## 5. Empirical Performance & Fine-Tuning Benchmarks

### 5.1 Apple Silicon M2 (16 GB) Quantization Report
Source: `benchmarks/quantization_report.json` (`Qwen/Qwen2.5-0.5B-Instruct`, MLX group-64)

| Precision / Variant | Disk Size (MB) | Compression vs. BF16 | Decode Speed (tok/s) | Speedup vs. BF16 | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BF16 / FP16 Baseline** | `953.28` | `1.00x` | `71.41` | `1.00x` | `1,071.65` |
| **MLX 8-bit (`q8`)** | `511.66` | `1.86x` smaller | `114.13` | `1.60x` | `651.48` |
| **MLX 4-bit (`q4`)** | `276.12` | **`3.45x` smaller** | **`137.95`** | **`1.93x`** | **`416.57`** |

```mermaid
xychart-beta
    title "Qwen2.5-0.5B Decode Speed on Apple M2 16GB (tokens/sec)"
    x-axis ["BF16 Baseline", "MLX 8-bit (q8)", "MLX 4-bit (q4)"]
    y-axis "Tokens / sec" 0 --> 160
    bar [71.41, 114.13, 137.95]
```

### 5.2 Google Colab NVIDIA A100-SXM4-40GB QLoRA Fine-Tuning
Source: `benchmarks/colab_a100_finetune_report.json` (`Qwen/Qwen2.5-7B-Instruct` → `kartikpathak100/brieflocal-qwen2.5-7b-lora`)

| Round | Epochs | Training Time (s) | Train Loss | Eval Loss | Eval Mean Token Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **v1 (Initial Grounded Split)** | 3 | `68.76` | `2.2756` | `2.0230` | `59.50%` |
| **v2 (Hard-Negative Split)** | 2 | `41.46` | **`1.8485`** | **`1.7924`** | **`63.29%`** |

### 5.3 Live 7B Tuned `risk_radar` Validation Run
- **Model:** `qwen2.5-7b-brieflocal-4bit` on Apple MacBook Air M2 (16 GB)
- **Workload:** 7-minute multi-speaker engineering meeting transcript (4 topics: CSV import timeout, webhook log spike, Android 14 deep-link regression, Meridian Logistics demo prep)
- **Measured Metrics:** **`8.89 tok/s`**, **`21.37 s`** total latency, **`4,868.89 MB`** peak RAM (well within `NFR-01` & `NFR-02`).

---

## 6. Defect Log & Resolution Summary

| Defect ID | Severity | Symptom Discovered | Root Cause | Resolution / Fix Commit | Status |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `DEF-01` | High | GitHub Actions CI failed with `ModuleNotFoundError: safetensors` | Missing runtime dependency declaration | Added `safetensors>=0.4.0` to `pyproject.toml` (`8172f4e`) | Closed |
| `DEF-02` | Medium | Flet Web CanvasKit rendered tofu `▯` glyphs & narrow composer/MCP card | Missing Unicode `→` in CanvasKit font; missing `expand=True` / `STRETCH` | Replaced with `·`, stretched composer/MCP containers (`fd52ae5`) | Closed |
| `DEF-03` | High | `mcp_config.py` wrote system Python path instead of `.venv/bin/brieflocal-mcp` | `Path(py).resolve().parent` dereferenced venv symlink | Changed to `Path(py).expanduser().absolute().parent` (`57f10f2`) | Closed |
| `DEF-04` | High | `structured.py` misattributed first-person commitments & duplicated inline dates | Missing speaker-prefix tracking & paren-due lifting | Added `_SPEAKER_PREFIX`, `_FIRST_PERSON_COMMIT`, `_PAREN_DUE_RE` (`57f10f2`, `de1c8aa`) | Closed |
| `DEF-05` | Medium | `memory.py` flagged `"Disable ... for Friday launch"` as conflicting polarity | Generic `pos` keyword (`launch`) matched alongside `neg` (`disable`) | Prioritized explicit change markers & `neg` verbs before `pos` (`de1c8aa`) | Closed |
| `DEF-06` | High | `risk_radar` leaked action items, inverted numeric directions & invented caveats | Permissive prompt & absent post-processing dedup | Rewrote 8-rule prompt + added `format_risk_radar_output()` (`d71018d`, `57ffd6d`) | Closed |

---

## 7. Requirements Traceability Matrix (RTM)

### 7.1 Functional Requirements Traceability

| Req ID | Requirement Summary | SDD Module(s) | Test Case(s) | Test File(s) | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `FR-01` | Native macOS mic capture & audio import | `voice_recorder.py`, `mic_recorder.swift` | `TC-01` | `test_v2_features.py` | Verified |
| `FR-02` | Offline INT8 Whisper STT | `stt_engine.py` | `TC-02` | `test_v2_features.py` *(HIL)* | Verified |
| `FR-03` | Caption parser & drop-folder watcher | `watcher.py` | `TC-03` | `test_v3_developer_workflows.py` | Verified |
| `FR-04` | Hardware auto-tuner & model registry | `hardware.py`, `model_registry.py` | `TC-04`, `TC-05` | `test_v2_features.py`, `test_model_registry.py` | Verified |
| `FR-05` | Quantized MLX LLM & 6 workflow modes | `llm_engine.py` | `TC-06`, `TC-07` | `test_llm_engine.py`, `test_pipeline.py` | Verified |
| `FR-06` | 4-stage 2-pass grounded validator | `pipeline.py` | `TC-08`, `TC-09`, `TC-10` | `test_pipeline.py`, `test_edge_cases.py` | Verified |
| `FR-07` | Schema v1.0 JSON & evidence anchoring | `structured.py` | `TC-11`, `TC-12` | `test_cli_and_mcp.py`, `test_v3_developer_workflows.py` | Verified |
| `FR-08` | Hybrid RAG memory (FTS5 + 256-dim RRF) | `memory.py`, `embeddings.py` | `TC-13`, `TC-14` | `test_v3_developer_workflows.py`, `test_edge_cases.py` | Verified |
| `FR-09` | Overdue actions & decision reversal diff | `memory.py` | `TC-15`, `TC-16` | `test_v3_developer_workflows.py` | Verified |
| `FR-10` | Codebase-aware glossary & entity linker | `glossary.py` | `TC-17` | `test_v3_developer_workflows.py` | Verified |
| `FR-11` | Vault sync & task exporters | `vault.py`, `exporter.py` | `TC-18` | `test_v3_developer_workflows.py` | Verified |
| `FR-12` | Read-only stdio MCP & IDE installer | `mcp_server.py`, `mcp_config.py` | `TC-19`, `TC-20` | `test_cli_and_mcp.py`, `test_v3_developer_workflows.py` | Verified |
| `FR-13` | Zero-GUI CLI & Apple Dark HIG UI | `cli.py`, `ui.py`, `main.py` | `TC-21`, `TC-22` | `test_cli_and_mcp.py`, `test_ui_smoke.py` | Verified |
| `FR-14` | Quantization, QLoRA & eval harness | `quantize.py`, `trainer.py`, `eval_harness.py`, `publish_hf.py` | `TC-23` | `test_quantize.py`, `test_training_and_eval.py` | Verified |

### 7.2 Non-Functional Requirements Traceability

| Req ID | Category | Design Control | Verification Evidence | Status |
| :--- | :--- | :--- | :--- | :---: |
| `NFR-01` | Performance | MLX 4-bit Metal decoding | `137.95 tok/s` (0.5B), `8.89 tok/s` (7B) | Verified |
| `NFR-02` | Memory Efficiency | Group-64 4-bit quantization + `hardware.py` | `416.57 MB` (0.5B), `4,868.89 MB` (7B) | Verified |
| `NFR-03` | Privacy & Air-Gap | `HF_HUB_OFFLINE=1`, `local_files_only=True`, WAV wipe | Static audit + `SECURITY.md` + `TC-02` | Verified |
| `NFR-04` | Security | `127.0.0.1`, `no_cdn=True`, `0700`/`0600`, parameterized SQL | `TC-14`, `TC-19`, `TC-24` | Verified |
| `NFR-05` | Reliability & Grounding | SQLite WAL + 2-pass validator + `format_risk_radar_output` | 110 / 110 tests (`TC-08`–`TC-10`) | Verified |
| `NFR-06` | Portability | Zero-GUI core isolation | GitHub Actions `ubuntu-latest` CI (108 passed) | Verified |
| `NFR-07` | Maintainability | 25 modular source files + 11 test modules | Code inventory & CI gate | Verified |
| `NFR-08` | Usability | Auto-tuner, `mcp install`, 5-step tutorial | `TC-20`, `TC-22`, live UI check | Verified |
| `NFR-09` | Legal & Consent | Recording consent notice, disclaimer, Apache-2.0 | `PRIVACY.md`, `TERMS.md`, `LICENSE` | Verified |
| `NFR-10` | Auditability | Verbatim evidence anchoring + JSON benchmarks | `TC-12`, `benchmarks/*.json` | Verified |
