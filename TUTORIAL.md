# BriefLocal Step-by-Step Tutorial

Welcome to **BriefLocal** — a 100% offline, grounded meeting context engine and zero-config local MCP server for developers and teams on Apple Silicon macOS (with zero-GUI CLI/MCP support on Linux & Windows too).

---

## 1. 60-Second Setup

```bash
git clone https://github.com/kartikpathak100/brieflocal.git
cd brieflocal
uv sync
uv pip install --python .venv/bin/python -e .
```

### Optional On-Device AI Weights (Apple Silicon)
To run local quantized LLMs on Apple Silicon Metal GPU and local INT8 Whisper speech-to-text:

```bash
# Quantize Qwen2.5-0.5B locally to 4-bit & 8-bit MLX (one-time)
uv run python src/brieflocal/quantize.py

# Cache INT8 Whisper tiny.en weights locally (one-time)
uv run python -c "from pathlib import Path; from brieflocal.stt_engine import download_model; download_model('tiny.en', Path('models'))"
```

> [!TIP]
> On Apple Silicon M2 (16 GB RAM), BriefLocal also supports the fine-tuned **Qwen 2.5 7B BriefLocal-Tuned (4-bit A100 LoRA)** model (`~4.0 GB`) or `3B` (`~1.6 GB`) selected automatically or via **Settings → Local LLM Models**.

---

## 2. Interactive Tour Inside BriefLocal Studio

Launch the web or desktop UI:

```bash
.venv/bin/brieflocal ui --web --port 8550
# Open http://127.0.0.1:8550
```

Click the **Tutorial** button in the top-right toolbar at any time to step through the 5-card interactive walkthrough inside the app:

1. **Capture & Drop-Folder** — Record live CoreAudio voice (`Mic`), drop an audio file (`.wav`, `.m4a`, `.mp3`, `.caf`), or click **Spoken Voice Demo**.
2. **2-Pass Grounded Extraction** — Run **Q3 Launch Sync** or paste notes; Pass 1 extracts structured JSON per turn block, `ground_check` filters ungrounded owners/deadlines, and Pass 2 renders a clean brief.
3. **Ask Memory & Decision Diffs** — Save any brief (**Save to Memory**), then search across weeks of meetings offline using hybrid **SQLite FTS5 + 256-dim semantic RRF**.
4. **Free Zero-Config Local MCP** — Connect Claude Desktop, Cursor, Claude Code, or Windsurf in a single CLI command with zero paywall.
5. **Quant Lab & Model Hub** — Benchmark BF16 vs 8-bit vs 4-bit MLX Metal throughput and install custom Hugging Face models tailored to your Mac's RAM & battery.

---

## 3. Lightweight CLI Workflows (Zero GUI Startup)

If you already record calls with macOS Voice Memos, Zoom, Meet, or `whisper.cpp`, run BriefLocal purely from your terminal alongside any recorder:

### Distill a Transcript or Piped Notes into Strict JSON
```bash
cat meeting.txt | .venv/bin/brieflocal distill - --repo . --json --save --title "API Latency Triage"
```
Every run returns versioned JSON (`schema_version: "1.0"`) containing `summary`, `blockers`, `partial_workarounds`, `decisions`, `action_items`, `risks`, verified `evidence` quotes/timestamps, and `linked_entities`. Add `--fast` (`--no-llm`) for instant deterministic rule-based extraction.

### Ingest Recordings, Captions (`.vtt`/`.srt`), or Drop Folders
```bash
# Ingest a Zoom/Meet WebVTT or SRT caption file + export Obsidian/Git Markdown
.venv/bin/brieflocal ingest call-transcript.vtt --repo . --export-md --json

# Watch a local folder incrementally (skips unchanged files automatically)
.venv/bin/brieflocal watch ~/Recordings --once --repo . --export-md
```

### Fix ASR Typos & Link Repo Files Automatically
Create a custom vocabulary JSON file (`vocab.json`):
```json
{
  "terms": ["ULPIN", "zstd", "BriefLocal"],
  "aliases": {
    "ul pin": "ULPIN",
    "z standard": "zstd"
  }
}
```
Pass `--repo /path/to/repo --vocab vocab.json` to `distill`, `ingest`, or `watch`:
- Corrects ASR typos before extraction (`z standard` → `zstd`).
- Links action items mentioning files or Git branches directly (`linked_files`, `linked_entities`).

---

## 4. Cross-Meeting Search, Overdue Actions & Task Exports

```bash
# Hybrid semantic + FTS5 keyword search (finds concepts even when wording differs)
.venv/bin/brieflocal search "webhook retention policy" --mode hybrid --json

# Trace decision changes & reversals chronologically with transcript citations
.venv/bin/brieflocal history "telemetry charts" --json

# Action item tracker (filter by owner, check overdue status, or mark complete)
.venv/bin/brieflocal actions --owner Priya --json
.venv/bin/brieflocal actions --overdue --json
.venv/bin/brieflocal actions --done 12

# Export action items idempotently to TODO.md, GitHub Issues, or Linear JSON
.venv/bin/brieflocal export --format todo --out TODO.md
.venv/bin/brieflocal export --format github --repo owner/repo          # Dry-run preview
.venv/bin/brieflocal export --format github --repo owner/repo --apply  # Create issues via gh CLI
.venv/bin/brieflocal export --format linear --team-key ENG --json

# Sync every saved meeting + INDEX.md with [[@Speaker]] wiki-links
.venv/bin/brieflocal sync-vault --vault ./docs/meetings
```

---

## 5. Connect Local MCP to Claude Desktop, Cursor & Claude Code (Free)

Unlike hosted or freemium tools that gate MCP behind paid subscriptions, BriefLocal includes full read-only stdio JSON-RPC MCP out of the box:

```bash
.venv/bin/brieflocal mcp install --client claude        # Claude Desktop
.venv/bin/brieflocal mcp install --client cursor        # Cursor (~/.cursor/mcp.json)
.venv/bin/brieflocal mcp install --client claude-code   # Claude Code (~/.claude.json)
.venv/bin/brieflocal mcp install --client windsurf      # Windsurf
.venv/bin/brieflocal mcp install --client print         # Preview JSON config safely
```

### Exposed MCP Capabilities (`2024-11-05`)
- **10 Read-Only Tools:** `search_meetings`, `list_open_actions`, `list_action_items`, `get_decision_history`, `list_decisions`, `list_blockers`, `link_meeting_to_repo`, `get_structured_brief`, `get_meeting`, `list_meetings`.
- **Native MCP Resources & Templates:** `meeting://latest`, `meeting://{id}`, `meeting://{id}/transcript`, `brieflocal://meetings`, `brieflocal://action-items`, `brieflocal://decisions`, `brieflocal://blockers`.

Try asking Cursor or Claude Code:
> *"Check `@meeting://latest` via BriefLocal, list overdue actions for Priya, and check `get_decision_history` for telemetry rollouts."*

---

## 6. Custom QLoRA Fine-Tuning (Optional)

Open [notebooks/brieflocal_colab_finetune.ipynb](notebooks/brieflocal_colab_finetune.ipynb) in Google Colab (T4/L4/A100), train on `training_data/v2/` grounded meeting examples, convert PEFT adapters with `brieflocal.trainer.convert_peft_to_mlx_adapter()`, and benchmark on held-out scenarios using `brieflocal.eval_harness`.
