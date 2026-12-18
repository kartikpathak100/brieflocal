# Deployment, Operations & User Manual — BriefLocal

> Concise, print-friendly operations guide for installing, running, backing up, and troubleshooting BriefLocal.
> For a guided hands-on walkthrough with example transcripts, see **[TUTORIAL.md](../../TUTORIAL.md)**.

---

## Document Control

| Field | Value |
| :--- | :--- |
| **Document ID** | `SE-05` |
| **Version** | 1.0 |
| **Date** | December 2026 |
| **Author** | Kartik Pathak (Ascent), LJ Polytechnic (LJ University), Ahmedabad, India |
| **Related Docs** | [INDEX.md](INDEX.md) · [SRS.md](SRS.md) · [SDD.md](SDD.md) · [TUTORIAL.md](../../TUTORIAL.md) |

---

## 1. System Requirements & Prerequisites

| Component | Minimum (CLI / Small Model) | Recommended (Full Studio + 7B) |
| :--- | :--- | :--- |
| **OS / Architecture** | macOS 13+ (ARM64) or Linux x86_64/ARM64 (CLI/MCP) | macOS 14+ on Apple Silicon (M1/M2/M3/M4) |
| **Memory (RAM)** | 8 GB Unified Memory | 16 GB+ Unified Memory |
| **Storage** | 2 GB free (0.5B 4-bit + Whisper base) | 10 GB+ free (7B 4-bit + STT + vault) |
| **Python** | Python 3.11 or 3.12 | Python 3.12 in isolated `.venv` |
| **Optional Tools** | — | `gh` CLI (GitHub Issue export), Xcode CLT (`swiftc` for live mic helper) |

---

## 2. Installation & Offline Provisioning

```bash
# 1. Clone and create virtual environment
git clone https://github.com/kartikpathak100/brieflocal.git
cd brieflocal
python3.12 -m venv .venv
source .venv/bin/activate

# 2. Install editable package (exposes `brieflocal` and `brieflocal-mcp`)
pip install --upgrade pip
pip install -e .

# 3. Verify CLI health & hardware auto-tuner recommendation
brieflocal status
```

**Air-Gapped Runtime Verification:** Once local model weights (e.g., `mlx-community` 4-bit or `kartikpathak100/brieflocal-qwen2.5-7b-lora`) and INT8 Whisper weights are cached, BriefLocal enforces offline execution automatically via:
- `HF_HUB_OFFLINE=1`
- `TRANSFORMERS_OFFLINE=1`
- `HF_HUB_DISABLE_TELEMETRY=1`
- `local_files_only=True`

---

## 3. Operating Modes Reference

### 3.1 Studio Web / Desktop UI (Apple Dark HIG)

```bash
.venv/bin/flet run --web --port 8550 src/main.py
```

Open `http://127.0.0.1:8550` in a browser. The server binds strictly to loopback (`127.0.0.1`) with `no_cdn=True`. Click **Guide** inside the Studio to launch the 5-step interactive tutorial modal.

### 3.2 Zero-GUI Lightweight CLI (`brieflocal`)

| Command | Purpose |
| :--- | :--- |
| `brieflocal status` | Display hardware profile, auto-tuned model recommendation, and DB stats |
| `brieflocal distill <file \| ->` | Run grounded structured extraction on a transcript file or `stdin` |
| `brieflocal ingest <file>` | Ingest transcript, audio, `.vtt`, or `.srt` into `memory.db` |
| `brieflocal search "<query>"` | Hybrid RRF semantic + FTS5 keyword search across past meetings |
| `brieflocal ask "<question>"` | Local cross-meeting Q&A with cited excerpts |
| `brieflocal actions` | List open or overdue action items (filter by `--owner`, `--overdue`) |
| `brieflocal decisions` | List finalized decisions across meetings |
| `brieflocal blockers` | List extracted root blockers and operational risks |
| `brieflocal history "<topic>"` | Chronological decision log with reversal detection |
| `brieflocal glossary` | Inspect codebase terms, fix STT typos, and link entities to repo files |
| `brieflocal sync-vault <dir>` | Sync Obsidian/Git Markdown notes with YAML frontmatter & `INDEX.md` |
| `brieflocal export` | Export reviewed action items to `TODO.md`, GitHub Issues (`gh`), or Linear |
| `brieflocal watch <dir>` | Incrementally watch a drop folder for audio/caption/text files |
| `brieflocal mcp install --client <name>` | Register `brieflocal-mcp` in `claude`, `cursor`, `claude-code`, or `windsurf` |
| `brieflocal mcp serve` | Run the read-only MCP JSON-RPC 2.0 server over `stdio` |
| `brieflocal ui` | Launch the local Studio UI |

### 3.3 Read-Only Local MCP Server (`brieflocal-mcp`)

Register once per IDE client (preserves existing server entries and resolves `.venv/bin/brieflocal-mcp` safely):

```bash
brieflocal mcp install --client claude
brieflocal mcp install --client cursor
```

Exposed interface (`PROTOCOL = "2024-11-05"`, strictly read-only):
- **Tools (10):** `search_meetings`, `list_open_actions`, `list_action_items`, `get_decision_history`, `list_decisions`, `list_blockers`, `link_meeting_to_repo`, `get_structured_brief`, `get_meeting`, `list_meetings`.
- **Static Resources (5):** `meeting://latest`, `brieflocal://meetings`, `brieflocal://action-items`, `brieflocal://decisions`, `brieflocal://blockers`.
- **Resource Templates (2):** `meeting://{id}`, `meeting://{id}/transcript`.

---

## 4. Data Storage, Backup, Retention & Secure Wipe

| Path | Mode | Contents |
| :--- | :---: | :--- |
| `~/.brieflocal/` | `0700` | Private per-user data directory |
| `~/.brieflocal/memory.db` | `0600` | SQLite WAL: meetings, chunks, FTS5 index, 256-dim vectors, action items |
| `~/.brieflocal/brieflocal.db` | `0600` | SQLite WAL: Studio briefs, daily usage counter, app settings |
| Temporary WAV files | Ephemeral | Auto-deleted immediately after Whisper transcription completes |

### Backup Local Memory

```bash
mkdir -p ~/brieflocal-backup
cp ~/.brieflocal/memory.db ~/.brieflocal/brieflocal.db ~/brieflocal-backup/
```

### Clean Reset / Secure Wipe

```bash
# Stop the Studio UI server first, then remove local state:
rm -rf ~/.brieflocal
```

---

## 5. Troubleshooting Matrix

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| Live mic recording captures silence or fails | macOS Microphone permission denied | Open **System Settings → Privacy & Security → Microphone** and enable Terminal / Python host; retry |
| Out-of-memory or sluggish decoding on 8 GB Mac | Selected 7B model exceeds safe RAM budget | Switch to a 4-bit `0.5B`, `1.5B`, or `3B` variant or follow `brieflocal status` auto-tuner recommendation |
| Whisper STT fails offline with missing model | INT8 Whisper cache not yet provisioned | Download/cache Whisper weights once while online, then re-run offline |
| IDE cannot launch `brieflocal-mcp` | Config points to system Python instead of venv binary | Re-run `brieflocal mcp install --client <name>` from inside `.venv` (uses symlink-safe path resolution) |
| `Address already in use` on port `8550` | Existing Studio server still bound to loopback | Stop the existing process or pass `--port 8551` to `flet run --web` |
| `gh` export fails | GitHub CLI missing or unauthenticated | Install `gh` and run `gh auth login`, or export locally to `TODO.md` |
| Output contains unverified owner or date | Small quantized model drift | Inspect the grounding check warning and verify against the cited transcript excerpt |
