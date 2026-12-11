"""Publish fine-tuned BriefLocal QLoRA weights & model cards to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ADAPTER_DIR = PROJECT_ROOT / "adapters" / "colab-qwen2.5-7b-v2"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "benchmarks" / "colab_a100_finetune_report.json"


def build_hf_model_card(
    repo_id: str,
    metrics: dict[str, Any] | None = None,
) -> str:
    """Build a YAML-frontmatter Hugging Face Model Card README.md for BriefLocal weights."""
    v1_t = (metrics or {}).get("v1_train_metrics") or {}
    v1_e = (metrics or {}).get("v1_eval_metrics") or {}
    v2_t = (metrics or {}).get("v2_train_metrics") or {}
    v2_e = (metrics or {}).get("v2_eval_metrics") or {}
    gpu = (metrics or {}).get("gpu", "NVIDIA A100-SXM4-40GB")
    base_model = (metrics or {}).get("base_model", "Qwen/Qwen2.5-7B-Instruct")

    def _fmt(val: Any, suffix: str = "") -> str:
        if isinstance(val, (int, float)):
            return f"{val:.4f}{suffix}"
        return "—"

    v1_acc = f"{v1_e['eval_mean_token_accuracy'] * 100:.2f}%" if isinstance(v1_e.get("eval_mean_token_accuracy"), (int, float)) else "—"
    v2_acc = f"{v2_e['eval_mean_token_accuracy'] * 100:.2f}%" if isinstance(v2_e.get("eval_mean_token_accuracy"), (int, float)) else "—"

    return f"""---
license: apache-2.0
base_model: {base_model}
library_name: peft
tags:
  - brieflocal
  - lora
  - qlora
  - meeting-notes
  - apple-silicon
  - mlx
---

# {repo_id}

Fine-tuned **QLoRA adapter** (`v2`, Round-1 + Round-2 hard-negative curriculum) for [**BriefLocal**](https://github.com/kartikpathak100/brieflocal) — 100% offline, NDA-safe meeting distillation on Apple Silicon.

## Training Details
- **Base Model:** `{base_model}` (4-bit NF4 QLoRA, `LoRA r=16, alpha=32`)
- **Hardware:** `{gpu}` (Google Colab)
- **Dataset:** Grounded 2-pass meeting extraction & plain-prose TL;DR splits (`48` v1 train / `52` v2 train / `8` valid / `8` test)

## Evaluation Results

| Round | Train Loss | Held-Out Eval Loss | Held-Out Token Accuracy |
| :--- | :---: | :---: | :---: |
| **Round 1 (`v1`)** | `{_fmt(v1_t.get('train_loss'))}` | `{_fmt(v1_e.get('eval_loss'))}` | `{v1_acc}` |
| **Round 2 (`v2` Hard-Negative Retrain)** | `{_fmt(v2_t.get('train_loss'))}` | `{_fmt(v2_e.get('eval_loss'))}` | `{v2_acc}` |

## Quick Usage

### PyTorch / PEFT
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("{base_model}", device_map="auto")
model = PeftModel.from_pretrained(base, "{repo_id}")
tokenizer = AutoTokenizer.from_pretrained("{repo_id}")
```

### Convert Merged Model to 4-bit Apple MLX (BriefLocal)
```bash
uv run python -m mlx_lm convert \\
  --hf-path /path/to/merged-model \\
  --mlx-path models/qwen2.5-7b-4bit -q --q-bits 4 --q-group-size 64
```
"""


def publish_adapter_to_hf(
    adapter_dir: Path,
    repo_id: str,
    *,
    metrics_path: Path | None = DEFAULT_REPORT_PATH,
    token: str | None = None,
    private: bool = False,
) -> str:
    """Validate adapter directory, write model card, and upload to Hugging Face Hub."""
    adapter_dir = Path(adapter_dir)
    if not (adapter_dir / "adapter_model.safetensors").exists():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {adapter_dir}")
    if not (adapter_dir / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")

    metrics: dict[str, Any] | None = None
    info_file = adapter_dir / "colab_run_info.json"
    if info_file.exists():
        metrics = json.loads(info_file.read_text(encoding="utf-8"))
    elif metrics_path and Path(metrics_path).exists():
        metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))

    (adapter_dir / "README.md").write_text(
        build_hf_model_card(repo_id, metrics=metrics),
        encoding="utf-8",
    )

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=private)
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="Upload BriefLocal QLoRA v2 adapter and A100 evaluation metrics",
    )
    return f"https://huggingface.co/{repo_id}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload BriefLocal trained adapter to Hugging Face Hub")
    parser.add_argument("--repo-id", required=True, help="Target HF repo ID, e.g. kartikpathak100/brieflocal-qwen2.5-7b-lora")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--token", default=None)
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    url = publish_adapter_to_hf(
        args.adapter_dir,
        args.repo_id,
        token=args.token,
        private=args.private,
    )
    print(json.dumps({"huggingface_url": url}, indent=2))


if __name__ == "__main__":
    main()
