# BriefLocal — Software Engineering Documentation Suite

> **100% Offline, Quantized & Grounded Meeting Intelligence Engine for Apple Silicon**
> Complete IEEE / ISO Software Engineering formalities portfolio prepared for academic submission, engineering review, and long-term maintenance.

---

## 1. Document Control

| Field | Value |
| :--- | :--- |
| **Project Title** | BriefLocal — Air-Gapped Local Meeting Intelligence & MCP Context Engine |
| **Documentation Suite Version** | 1.0 (Aligned to Release `v0.2.0` / `main` @ `57ffd6d`) |
| **Author** | Kartik Pathak (Ascent) |
| **Academic Program** | 3-Year Diploma in Computer Engineering (AI & ML Specialization) |
| **Institution** | LJ Polytechnic (LJ University), Ahmedabad, India |
| **Date** | December 2026 |
| **Repository** | <https://github.com/kartikpathak100/brieflocal> |
| **Model Weights** | <https://huggingface.co/kartikpathak100/brieflocal-qwen2.5-7b-lora> |
| **License** | Apache License 2.0 (`Apache-2.0`) |
| **Status** | Approved Baseline |

---

## 2. Artifact Registry

| Code | Artifact | Standard Reference | Primary Audience |
| :--- | :--- | :--- | :--- |
| `SE-01` | **[Software Requirements Specification (SRS)](SRS.md)** | IEEE 830 / ISO/IEC/IEEE 29148 | Stakeholders, Reviewers, QA, Developers |
| `SE-02` | **[Software Design Document (SDD)](SDD.md)** | IEEE 1016 (with UML, DFD & ER) | Architects, Developers, Maintainers |
| `SE-03` | **[Software Test Plan, Verification Report & RTM](TEST_PLAN.md)** | IEEE 829 | QA Engineers, Reviewers, CI Maintainers |
| `SE-04` | **[Software Project Management Plan (SPMP)](PROJECT_MANAGEMENT.md)** | IEEE 1058 / Basic COCOMO | Project Leads, Academic Evaluators |
| `SE-05` | **[Deployment, Operations & User Manual](USER_MANUAL.md)** | Print-Friendly Ops Reference | End Users, CLI/MCP Operators |

### Companion Repository Governance & Technical Documents

| Document | Purpose |
| :--- | :--- |
| [README.md](../../README.md) | Project overview, architecture highlights, quickstart & benchmarks |
| [TUTORIAL.md](../../TUTORIAL.md) | Step-by-step hands-on walkthrough of UI, CLI & MCP workflows |
| [STRATEGY.md](../../STRATEGY.md) | Market positioning & competitive analysis vs. SaaS / OSS tools |
| [SECURITY.md](../../SECURITY.md) | Threat model, air-gap flags, loopback binding & vulnerability reporting |
| [PRIVACY.md](../../PRIVACY.md) | Zero-telemetry policy, local data ownership & ephemeral audio handling |
| [TERMS.md](../../TERMS.md) | Usage terms and AI verification disclaimer |
| [CONTRIBUTING.md](../../CONTRIBUTING.md) | Contribution workflow, coding conventions & PR checklist |
| [CHANGELOG.md](../../CHANGELOG.md) | Versioned release history |
| [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md) | Upstream model, runtime & library license notices |

---

## 3. SDLC & Engineering Snapshot

BriefLocal follows an **Iterative and Incremental Agile SDLC** tailored for quantized on-device LLM development, combining rapid vertical slices with strict deterministic regression tests and automated CI gates.

| Metric | Verified Value | Source / Verification |
| :--- | :--- | :--- |
| **Source Codebase (`src/`)** | **10,254 LOC** (`10.254 KLOC`) across **25 files** | 24 Python files + 1 Swift CoreAudio helper |
| **Automated Test Suite (`tests/`)** | **2,604 LOC** (`2.604 KLOC`) across **11 test modules** | **110 passing tests** locally (108 CI + 2 HW-only) |
| **Total Repository Code** | **12,858 LOC** (`12.858 KLOC`) | Excludes datasets, docs & notebooks |
| **Quantization Speedup (0.5B MLX)** | **1.93x faster**, **3.45x smaller** (4-bit vs. BF16) | `benchmarks/quantization_report.json` |
| **Fine-Tuned Accuracy (7B QLoRA v2)** | `eval_mean_token_accuracy`: **59.50% → 63.29%** | `benchmarks/colab_a100_finetune_report.json` |
| **MCP Interface Surface** | Protocol `2024-11-05`, **10 read-only tools**, 5 static + 2 template resources | `src/brieflocal/mcp_server.py` |
| **Runtime Privacy Guarantee** | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `127.0.0.1`, `0700`/`0600` ACLs | `src/main.py`, `storage.py`, `memory.py` |

---

## 4. Print & Navigation Guide

- All documents under `docs/se/` use plain, print-friendly Markdown tables, numbered sections, and standards-compliant Mermaid diagrams (`flowchart`, `sequenceDiagram`, `stateDiagram-v2`, `classDiagram`, `erDiagram`, `xychart-beta`).
- When exporting to PDF for academic submission, print in order: `INDEX.md` → `SRS.md` → `SDD.md` → `TEST_PLAN.md` → `PROJECT_MANAGEMENT.md` → `USER_MANUAL.md`.
- Every requirement (`FR-01`..`FR-14`, `NFR-01`..`NFR-10`) is forward- and backward-traced in the [Requirements Traceability Matrix](TEST_PLAN.md#7-requirements-traceability-matrix-rtm).
