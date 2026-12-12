# Contributing to BriefLocal

Thanks for contributing to **BriefLocal**! Every contribution should preserve our core promise: **100% offline, NDA-safe, zero-paywall local AI** on Apple Silicon and cross-platform desktops.

## Development Setup

```bash
git clone https://github.com/kartikpathak100/brieflocal.git
cd brieflocal
uv sync
uv run pytest -v
```

> On headless CI or Linux environments without Apple Metal GPU, run the non-Metal deterministic suite:
> ```bash
> PYTHONPATH=src uv run pytest -v -k "not test_live_quantized_4bit_mlx_inference and not test_local_spoken_wav_to_int8_whisper_stt"
> ```

## High-Impact Areas Open for PRs
- **Speaker Diarization & Acoustic Echo Cancellation (AEC3):** Native `ScreenCaptureKit` system audio capture alongside mic input.
- **Additional QLoRA Synthetic Domains:** Grounded multi-speaker scenarios validated with `brieflocal.trainer.validate_and_ground_scenario()`.
- **Local Model Hub Quantization Recipes:** Tested `ModelSpec` presets with verified RAM/latency telemetry.
- **Obsidian / Logseq / MCP Extensions:** New read-only MCP tools and cross-meeting graph visualizations.

## Guidelines
1. Never introduce outbound network telemetry, analytics SDKs, or cloud-only fallback paths at runtime.
2. Add deterministic unit tests in `tests/` for any pipeline, grounding, storage, or registry change.
3. Keep Model Hub weights (`models/`, `adapters/`) out of Git commits — use GitHub Releases or Hugging Face Hub (`brieflocal.publish_hf`).
