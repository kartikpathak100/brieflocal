# BriefLocal — Competitive Strategy & Go-To-Market Playbook

## 1. Competitive Landscape (2026)

| Product | Architecture & Privacy | Local LLM & Model Flexibility | Cross-Meeting Memory (RAG) | Native AI Agent Integration | Cost Model |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Otter.ai / Fireflies.ai** | Cloud bots join calls & upload audio/transcripts to SaaS servers | Closed cloud models only | Cloud search (paid tiers) | Cloud API / Zapier | `$17–$30/mo` per seat |
| **Granola** | Local audio capture, **sends transcripts to cloud LLMs** | Closed cloud models | Limited workspace notes | None | `$18+/mo` |
| **MacWhisper** | Native macOS Whisper transcription | Local Whisper + BYOK cloud/Ollama | None (isolated `.whisper` / text files) | None | `$29–$60` Pro license |
| **Meetily** (10k+ GitHub ★) | Local capture + external Ollama / llama.cpp setup | Requires manual Ollama/model setup | Basic local notes | None | Free OSS |
| **OpenWhispr** (5.9k+ ★) | Local dictation, cloud sync paywall on iOS | Manual model config | Dictation-first, not meeting RAG | None | OSS + Paid mobile sync |
| **BriefLocal** | **100% Air-Gapped On-Device** (`AVFoundation` + INT8 Whisper + MLX) | **Zero-config Hardware Auto-Tuner + Extensible Model Hub** (0.5B–3B+ Qwen/Llama/Gemma/Custom HF) | **Offline SQLite FTS5 Cross-Meeting RAG + Action Tracker** | **Built-in Read-Only MCP Server** (Claude Desktop / Cursor) + Obsidian `.md` | **100% Free OSS Core** (`$0` server cost) |

---

## 2. Four Defensible Wedges to Win Users & GitHub Stars

### Wedge 1: "Zero-Config Edge AI" (Hardware Auto-Tuner + Multi-Model Hub)
Most open-source local AI apps fail non-expert users because they force people to install Ollama, pick GGUF quantizations (`Q4_K_M` vs `Q8_0`), or crash 8 GB laptops with OOM errors.
- **BriefLocal solves this automatically:** `hardware.py` inspects RAM (`8 GB` vs `16 GB` vs `24+ GB`), CPU core count, and battery/AC state on startup, automatically selecting `4-bit` vs `8-bit` vs `1.5B/3B` and bounding context length. Power users can also click **Add Custom Model** to quantize any Hugging Face repo into MLX 4-bit/8-bit in one click.

### Wedge 2: Cross-Meeting Memory, Not Disconnected Notes ("Ask Your Past Meetings")
Competitors dump isolated `.md` files that nobody reads two weeks later.
- **BriefLocal indexes every transcript + extracted decision + action item into SQLite FTS5**, letting users ask *"What did Acme promise three weeks ago vs. today?"* offline with cited sources `[1]` and a unified **Open Action Items** checklist across all calls.

### Wedge 3: AI-Agent-Native via Local MCP Server + Obsidian Vault
Developers and founders using **Claude Desktop**, **Cursor**, or **Obsidian** don't want another walled garden.
- **BriefLocal ships a zero-dependency stdio MCP server** (`src/brieflocal/mcp_server.py`) and **YAML-frontmatter Markdown exporter** (`~/BriefLocal Vault`) out of the box—turning every spoken meeting into live context for coding & writing agents.

### Wedge 4: Dual-Quantized $0-Marginal-Cost Architecture
Running **INT8 CTranslate2 Whisper** on CPU (`19x real-time`) alongside **4-bit Apple MLX LLMs** on Metal GPU (`138–167 tok/s`) keeps total RAM under ~850 MB with **$0 cloud token cost**—meaning BriefLocal works on airplanes, inside NDA-restricted banks/defense contractors, and offline workspaces.

---

## 3. Growth & Monetization Roadmap (Solo Developer, No LLC Needed)

### Phase 1 — Open-Source Distribution & GitHub Stars (Weeks 1–4)
1. **45-Second Hero Demo GIF in `README.md`:** Show one continuous shot: *Record/Spoken Sample -> 19x RT Whisper Transcription -> 165 tok/s 4-bit Distillation -> Ask Past Meetings `[1]` Citation*.
2. **High-Intent Launch Channels:**
   - **Hacker News (`Show HN`):** Angle = *"Ask HN / Show HN: I quantized Qwen2.5-0.5B to 4-bit MLX (276 MB) + INT8 Whisper to build an air-gapped meeting memory with an MCP server"*.
   - **`r/LocalLLaMA` & `r/macapps`:** Lead with the **real M2 Apple Silicon benchmark table** (`3.45x` smaller, `1.93x` faster) and zero-Ollama setup.
   - **Obsidian & MCP Directories:** Submit `mcp_server.py` to `awesome-mcp-servers` and `modelcontextprotocol/servers` lists.

### Phase 2 — Technical Moat Upgrades (Next 2 Milestones)
1. **Dual-Channel System Audio + AEC (`ScreenCaptureKit` + WebRTC AEC3):** Capture Zoom/Meet system audio + mic simultaneously without headphones and strip speaker echo cleanly.
2. **LAN Peer-to-Peer Mobile Companion (Flet iOS/Android):** Record in-person meetings on a phone and transfer encrypted `.wav` over local Wi-Fi straight to the Mac's Whisper/MLX pipeline (no iCloud or cloud server required).
3. **Hybrid Vector + BM25 Search (`sqlite-vec` / quantized MiniLM embeddings):** Upgrade keyword FTS5 search with semantic similarity for paraphrased queries.

### Phase 3 — Optional Solo-Dev Revenue Layer (Zero Paywall on OSS Core)
Keep the Python/GitHub repository **100% free & Apache-2.0**, and monetize **convenience & enterprise polish** as an individual developer via a **Merchant of Record (Lemon Squeezy or Paddle)**—which handles US sales tax & EU/UK VAT automatically with just a personal PAN/bank account (no LLC required):
- **Signed, Notarized Universal `.dmg` Installer (`$29–$39` One-Time):** 1-click Mac drag-and-drop app pre-bundled with Python + MLX + Whisper weights (no terminal, no `uv`, no `xcode-select`).
- **Team / Consultant Pack (`$49–$79`):** Encrypted SQLCipher Vault (`AES-256`), custom CRM JSON webhook templates (Linear / Notion / HubSpot local sync), and priority signed updates.
