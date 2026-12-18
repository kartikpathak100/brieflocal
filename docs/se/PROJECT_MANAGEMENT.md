# Software Project Management Plan (SPMP) — BriefLocal

**Standard Reference:** IEEE Std 1058-1998 & Boehm's Basic COCOMO Model

---

## Document Control

| Field | Value |
| :--- | :--- |
| **Document ID** | `SE-04` |
| **Version** | 1.0 |
| **Date** | December 2026 |
| **Project Lead / Author** | Kartik Pathak (Ascent), Diploma in Computer Engineering (AI & ML) |
| **Institution** | LJ Polytechnic (LJ University), Ahmedabad, India |
| **Baseline** | BriefLocal Release `v0.2.0` (`main` @ `57ffd6d`) |
| **Related Docs** | [INDEX.md](INDEX.md) · [SRS.md](SRS.md) · [SDD.md](SDD.md) · [TEST_PLAN.md](TEST_PLAN.md) |

---

## 1. Project Charter & Objectives

- **Vision:** Deliver a zero-cost, 100% offline meeting intelligence and MCP context engine for Apple Silicon and developer CLI workflows — eliminating cloud privacy risk, brittle Ollama/FFmpeg setup, and small-model hallucinations.
- **Primary Deliverables:** Native macOS audio + offline Whisper pipeline, 4-stage 2-pass grounded MLX engine, Colab A100 QLoRA weights (`v0.2.0`), cross-meeting hybrid RAG + MCP server, responsive Apple Dark HIG Studio UI, 110 automated tests, and IEEE SE documentation suite.
- **Governance:** Open-source under `Apache-2.0`; continuous verification via GitHub Actions CI.

---

## 2. SDLC Process Model Selection

BriefLocal adopts an **Iterative & Incremental Agile SDLC** rather than Waterfall or rigid Spiral planning.

| Model | Suitability for BriefLocal | Decision |
| :--- | :--- | :--- |
| **Waterfall** | Assumes frozen prompts and model behavior upfront; poorly suited when empirical testing on 3B/7B quantized outputs surfaces hallucination modes mid-project | Rejected |
| **Spiral** | Strong risk-analysis loop, but heavy governance overhead disproportionate for a solo/small open-source engineering project | Partial concepts adopted (risk register) |
| **Iterative Agile** | Delivers shippable vertical slices (Audio → Grounded 2-Pass → QLoRA → RAG/MCP → UI/SE Docs) with automated regression tests guarding every iteration | **Selected** |

---

## 3. Work Breakdown Structure (WBS) & 5-Phase Roadmap

```mermaid
flowchart LR
    P1["Phase 1: Core Audio, Whisper STT & MLX 4-bit"] --> P2["Phase 2: 2-Pass Grounded Pipeline & 6 Workflows"]
    P2 --> P3["Phase 3: QLoRA Dataset, Colab A100 & HF Release"]
    P3 --> P4["Phase 4: Hybrid RAG, MCP Server & v3 Dev Workflows"]
    P4 --> P5["Phase 5: Apple HIG UI, Tutorial, CI & SE Docs"]
```

| Phase | Milestone | Key WBS Deliverables | Primary Modules / Artifacts | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Phase 1** | Local Inference Foundation | Native Swift mic capture, `afconvert` normalization, INT8 Whisper STT, MLX 4-bit/8-bit quantizer, hardware auto-tuner | `mic_recorder.swift`, `voice_recorder.py`, `stt_engine.py`, `quantize.py`, `hardware.py` | Complete |
| **Phase 2** | Grounded Extraction Engine | 4-stage 2-pass pipeline, deterministic owner/date validator, 6 workflow modes, anti-dict/dedup cleanup | `pipeline.py`, `llm_engine.py`, `structured.py`, `storage.py` | Complete |
| **Phase 3** | Domain Fine-Tuning (`v0.2.0`) | Multi-scenario JSONL splits (v1 & v2 hard negatives), Colab A100 QLoRA notebook, eval harness, Hugging Face publishing | `trainer.py`, `eval_harness.py`, `publish_hf.py`, `notebooks/`, `benchmarks/` | Complete |
| **Phase 4** | Cross-Meeting RAG & MCP (v3) | SQLite WAL + FTS5 + 256-dim RRF search, overdue actions, decision diffs, repo glossary, vault sync, exporters, `.vtt`/`.srt` watcher, read-only MCP `2024-11-05`, CLI | `embeddings.py`, `memory.py`, `glossary.py`, `vault.py`, `exporter.py`, `watcher.py`, `mcp_server.py`, `mcp_config.py`, `cli.py` | Complete |
| **Phase 5** | Polish, Hardening & Formalities | Apple Dark HIG responsive Studio UI, native animations, 5-step tutorial, 8-rule `risk_radar` hardening, GitHub Actions CI, IEEE SE suite | `ui.py`, `TUTORIAL.md`, `ci.yml`, `docs/se/*.md`, `README.md` | Complete |

---

## 4. Effort, Schedule & Team Estimation (Basic COCOMO)

### 4.1 Measured Codebase Size

| Segment | File Count | Lines of Code (LOC) | Size (KLOC) |
| :--- | :---: | :---: | :---: |
| **Source Code (`src/`)** | 25 | `10,254` | **`10.254`** |
| **Test Suite (`tests/`)** | 11 | `2,604` | `2.604` |
| **Total Repository Code** | 36 | `12,858` | `12.858` |

Per standard COCOMO convention, estimation uses **delivered source code size (`10.254 KLOC`)** (excluding test harnesses, datasets, notebooks, and documentation).

### 4.2 Basic COCOMO Equations

$$E = a \times (\text{KLOC})^{b} \quad [\text{person-months}]$$
$$D = c \times E^{d} \quad [\text{months}]$$
$$P = \frac{E}{D} \quad [\text{average team size, persons}]$$
$$\text{Productivity} = \frac{\text{LOC}}{E} \quad [\text{LOC / person-month}]$$

### 4.3 Mode Calculations (`KLOC = 10.254`)

| COCOMO Mode | Constants (`a, b, c, d`) | Effort $E$ (PM) | Schedule $D$ (Months) | Avg. Team $P$ (Persons) | Productivity (LOC/PM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Organic Mode** *(Primary)* | `2.4, 1.05, 2.5, 0.38` | **`27.65`** | **`8.83`** | **`3.13`** | **`370.9`** |
| **Semi-Detached Mode** *(Comparison)* | `3.0, 1.12, 2.5, 0.35` | `40.67` | `9.15` | `4.45` | `252.1` |

**Step-by-step Organic Mode verification:**
- $E = 2.4 \times (10.254)^{1.05} = 2.4 \times 11.519 \approx 27.65\text{ person-months}$
- $D = 2.5 \times (27.65)^{0.38} = 2.5 \times 3.532 \approx 8.83\text{ months}$
- $P = 27.65 / 8.83 \approx 3.13\text{ persons}$
- $\text{Productivity} = 10{,}254 / 27.65 \approx 370.9\text{ LOC/PM}$

> **Academic Note on Actual Velocity:** Boehm's 1981 Basic COCOMO models traditional manual teams without modern Python ecosystems, open-weight ML libraries, or AI-assisted coding workflows. In practice, BriefLocal was built far faster by a solo developer leveraging reusable OSS primitives (`mlx-lm`, `faster-whisper`, `flet`, SQLite FTS5) and agentic AI acceleration. The COCOMO baseline remains valuable for estimating traditional team staffing, maintenance scope, and institutional project sizing.

---

## 5. Risk Management Plan & Risk Register (`R-01` – `R-10`)

Scale: **Prob.** (Low / Medium / High), **Impact** (Low / Medium / High / Critical).

| ID | Risk Description | Category | Prob. | Impact | Mitigation Strategy | Contingency Plan |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `R-01` | Small quantized LLM (3B–7B) hallucinates owners, dates, or caves | ML Quality | High | High | 4-stage 2-pass pipeline, deterministic grounding validator, 8-rule `risk_radar` prompt, `format_risk_radar_output` | Fall back to `anchor_evidence()` low-confidence flag & disclaimer |
| `R-02` | Unified-memory OOM / thermal throttling on 8 GB / 16 GB Macs | Performance | Medium | High | `hardware.py` auto-tuner defaults to 4-bit MLX; `model_registry.py` RAM fit checks | Prompt user to select smaller variant (`0.5B`/`1.5B`/`3B` 4-bit) |
| `R-03` | Accidental outbound network call violating air-gap claim | Privacy | Low | Critical | Enforce `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`, `no_cdn=True`, `127.0.0.1` | Audit via offline runtime test & `SECURITY.md` checklist |
| `R-04` | Legal non-compliance from recording calls without consent | Legal | Medium | High | Prominent consent notices in `PRIVACY.md`, `TERMS.md`, and UI; ephemeral WAV wipe | Restrict to imported authorized transcripts/recordings |
| `R-05` | macOS Microphone TCC permission silently blocking audio capture | Platform | Medium | Medium | Native Swift `AVAudioRecorder` error feedback + clear troubleshooting in `USER_MANUAL.md` | Allow drag/drop audio or `.vtt`/`.srt` caption import |
| `R-06` | Upstream dependency ABI/missing package breaking CI | Dependency | Medium | Medium | Pin minimum bounds in `pyproject.toml` (e.g., `safetensors>=0.4.0`), automated CI on push | Revert/pin broken version via PR CI gate |
| `R-07` | Flet Web CanvasKit missing glyph rendering (`▯`) or layout clipping | UI/UX | Medium | Low | Use standard ASCII/supported punctuation, `expand=True`, browser visual verification | Update icon/separator tokens and re-verify in browser |
| `R-08` | SQLite FTS5 syntax error or lock contention during concurrent MCP + UI access | Reliability | Low | Medium | `PRAGMA journal_mode=WAL`, 10 s timeout, safe `fts_query()` tokenizer | Retry read or fall back to semantic vector mode |
| `R-09` | Venv symlink dereferencing breaking IDE MCP launcher | Integration | Medium | High | Resolve binary via `Path(py).expanduser().absolute().parent` (`mcp_config.py`) | Manual JSON config snippet documented in `USER_MANUAL.md` |
| `R-10` | Acoustic echo / speaker bleed on open-mic speakerphone calls | Audio | Medium | Medium | Recommend headphones in docs; Silero VAD skips silence segments | Planned WebRTC AEC3 + speaker diarization in future release |

---

## 6. Software Quality Assurance (SQA) & Configuration Management (SCM)

### 6.1 SQA Practices
- **Automated Gate:** Every commit/PR triggers `.github/workflows/ci.yml` (`ubuntu-latest`, Python 3.12), requiring **108/108** deterministic tests to pass.
- **HIL Spot-Checks:** Apple Silicon Metal GPU and Whisper STT tests run locally before release tags.
- **Schema & Grounding Guards:** `structured.py` enforces canonical JSON v1.0; `pipeline.py` enforces deduplication and owner/deadline verification.
- **Code Reviews & Templates:** `.github/ISSUE_TEMPLATE/` and `PULL_REQUEST_TEMPLATE.md` standardize defect reports and change validation.

### 6.2 SCM & Versioning Policy
- **VCS:** Git hosted on GitHub (`kartikpathak100/brieflocal`, primary branch `main`).
- **Commit Convention:** Conventional prefixes (`feat:`, `fix:`, `docs:`, `test:`).
- **Release Versioning:** Semantic Versioning (`MAJOR.MINOR.PATCH`); current published weight release is **`v0.2.0`** paired with Hugging Face repo `kartikpathak100/brieflocal-qwen2.5-7b-lora`.
- **Artifact Hygiene:** Large local model weights, `.db` stores, and temp recordings are excluded via `.gitignore`.

---

## 7. Software Maintenance & Evolution Plan

| Maintenance Type | Planned / Ongoing Activities |
| :--- | :--- |
| **Corrective** | Rapid patching of prompt edge cases, grounding regressions, UI rendering glitches, and CI dependency breaks |
| **Adaptive** | Track Apple Silicon generations (M3/M4/M5), macOS AVFoundation updates, Python 3.13+, and newer Qwen/Gemma quantized checkpoints |
| **Perfective** | Add WebRTC AEC3 echo cancellation, persistent speaker diarization/voiceprints, and encrypted LAN mobile-to-desktop offline sync |
| **Preventive** | Expand `tests/test_edge_cases.py`, add v3 hard-negative QLoRA training pairs, and maintain quarterly dependency security reviews |
