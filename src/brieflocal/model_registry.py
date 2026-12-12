"""Extensible local model registry for BriefLocal (built-in + custom Hugging Face models)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_VALID_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_VALID_HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing a local quantized LLM option."""

    id: str
    name: str
    hf_repo: str
    bits: int
    est_disk_mb: int
    min_ram_gb: float
    tier: str  # "light", "balanced", "pro"
    description: str
    custom: bool = False
    mlx_repo: str = ""


BUILTIN_MODELS: list[ModelSpec] = [
    ModelSpec(
        id="qwen2.5-0.5b-4bit",
        name="Qwen 2.5 0.5B (4-bit)",
        hf_repo="Qwen/Qwen2.5-0.5B-Instruct",
        bits=4,
        est_disk_mb=276,
        min_ram_gb=4.0,
        tier="light",
        description="Ultra-fast 138-167 tok/s. Ideal for 8 GB laptops & battery mode.",
    ),
    ModelSpec(
        id="qwen2.5-0.5b-8bit",
        name="Qwen 2.5 0.5B (8-bit)",
        hf_repo="Qwen/Qwen2.5-0.5B-Instruct",
        bits=8,
        est_disk_mb=512,
        min_ram_gb=8.0,
        tier="light",
        description="Higher precision 0.5B weights (114 tok/s, 651 MB peak RAM).",
    ),
    ModelSpec(
        id="qwen2.5-1.5b-4bit",
        name="Qwen 2.5 1.5B (4-bit)",
        hf_repo="Qwen/Qwen2.5-1.5B-Instruct",
        bits=4,
        est_disk_mb=920,
        min_ram_gb=8.0,
        tier="balanced",
        description="Stronger reasoning & JSON extraction for 8-16 GB Macs.",
        mlx_repo="mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    ),
    ModelSpec(
        id="llama-3.2-1b-4bit",
        name="Llama 3.2 1B (4-bit)",
        hf_repo="meta-llama/Llama-3.2-1B-Instruct",
        bits=4,
        est_disk_mb=700,
        min_ram_gb=8.0,
        tier="balanced",
        description="Meta's compact 1B instruction model (requires HF access if gated).",
    ),
    ModelSpec(
        id="gemma-2-2b-4bit",
        name="Gemma 2 2B (4-bit)",
        hf_repo="google/gemma-2-2b-it",
        bits=4,
        est_disk_mb=1500,
        min_ram_gb=16.0,
        tier="pro",
        description="High-clarity Google Gemma 2B prose for 16 GB+ Macs.",
    ),
    ModelSpec(
        id="qwen2.5-3b-4bit",
        name="Qwen 2.5 3B (4-bit)",
        hf_repo="Qwen/Qwen2.5-3B-Instruct",
        bits=4,
        est_disk_mb=1740,
        min_ram_gb=16.0,
        tier="pro",
        description="Deep multi-speaker reasoning & accurate action items for 16-24 GB+ Macs.",
        mlx_repo="mlx-community/Qwen2.5-3B-Instruct-4bit",
    ),
    ModelSpec(
        id="qwen2.5-3b-brieflocal-4bit",
        name="Qwen 2.5 3B BriefLocal-Tuned (4-bit LoRA)",
        hf_repo="Qwen/Qwen2.5-3B-Instruct",
        bits=4,
        est_disk_mb=1740,
        min_ram_gb=12.0,
        tier="pro",
        description="Custom QLoRA fine-tuned on BriefLocal's 2-pass meeting extraction & grounding dataset (v1 + v2 retrained).",
        mlx_repo="mlx-community/Qwen2.5-3B-Instruct-4bit",
    ),
    ModelSpec(
        id="qwen2.5-7b-4bit",
        name="Qwen 2.5 7B (4-bit)",
        hf_repo="Qwen/Qwen2.5-7B-Instruct",
        bits=4,
        est_disk_mb=4200,
        min_ram_gb=20.0,
        tier="pro",
        description="Near-cloud reasoning & full speaker recall for 20 GB+ Apple Silicon Macs.",
        mlx_repo="mlx-community/Qwen2.5-7B-Instruct-4bit",
    ),
    ModelSpec(
        id="qwen2.5-7b-brieflocal-4bit",
        name="Qwen 2.5 7B BriefLocal-Tuned (4-bit A100 LoRA)",
        hf_repo="kartikpathak100/brieflocal-qwen2.5-7b-lora",
        bits=4,
        est_disk_mb=4200,
        min_ram_gb=12.0,
        tier="pro",
        description="Colab A100-trained Qwen 2.5 7B v2 QLoRA model fused into 4-bit Apple Silicon MLX.",
        mlx_repo="mlx-community/Qwen2.5-7B-Instruct-4bit",
    ),
]

LEGACY_ALIASES: dict[str, str] = {
    "4bit": "qwen2.5-0.5b-4bit",
    "8bit": "qwen2.5-0.5b-8bit",
}


def resolve_model_id(model_id: str) -> str:
    """Resolve legacy shorthand ('4bit'/'8bit') to canonical ModelSpec ID."""
    return LEGACY_ALIASES.get(model_id, model_id)


def fits_hardware(spec: ModelSpec, ram_gb: float) -> str:
    """Classify memory compatibility: 'optimal', 'tight', or 'too_large'."""
    if ram_gb >= spec.min_ram_gb * 1.5:
        return "optimal"
    if ram_gb >= spec.min_ram_gb:
        return "tight"
    return "too_large"


class ModelRegistry:
    """Manages built-in and user-registered custom local MLX models."""

    def __init__(self, custom_path: Path | None = None) -> None:
        if custom_path is None:
            d = Path.home() / ".brieflocal"
            d.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass
            self.custom_path = d / "custom_models.json"
        else:
            self.custom_path = Path(custom_path)
            self.custom_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_custom(self) -> list[ModelSpec]:
        if not self.custom_path.exists():
            return []
        try:
            raw = json.loads(self.custom_path.read_text(encoding="utf-8"))
        except Exception:
            return []
        if not isinstance(raw, list):
            return []
        specs: list[ModelSpec] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id", "")).strip()
            hf_repo = str(item.get("hf_repo", "")).strip()
            if not _VALID_SLUG_RE.match(mid) or not _VALID_HF_REPO_RE.match(hf_repo):
                continue
            bits = 8 if int(item.get("bits", 4)) == 8 else 4
            specs.append(
                ModelSpec(
                    id=mid,
                    name=str(item.get("name", mid)).strip() or mid,
                    hf_repo=hf_repo,
                    bits=bits,
                    est_disk_mb=max(100, int(item.get("est_disk_mb", 900))),
                    min_ram_gb=max(2.0, float(item.get("min_ram_gb", 8.0))),
                    tier=str(item.get("tier", "balanced")),
                    description=str(item.get("description", "Custom local quantized HF model.")),
                    custom=True,
                )
            )
        return specs

    def _save_custom(self, custom_specs: list[ModelSpec]) -> None:
        payload = [asdict(s) for s in custom_specs]
        self.custom_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_models(self) -> list[ModelSpec]:
        """Return all built-in + custom models."""
        by_id: dict[str, ModelSpec] = {m.id: m for m in BUILTIN_MODELS}
        for c in self._load_custom():
            by_id[c.id] = c
        return list(by_id.values())

    def get(self, model_id: str) -> ModelSpec | None:
        canonical = resolve_model_id(model_id)
        for m in self.list_models():
            if m.id == canonical:
                return m
        return None

    def is_known_id(self, model_id: str) -> bool:
        """True if model_id is a valid legacy alias, built-in ID, or registered custom model."""
        if model_id in LEGACY_ALIASES:
            return True
        return self.get(model_id) is not None

    def add_custom_model(
        self,
        model_id: str,
        name: str,
        hf_repo: str,
        bits: int = 4,
        min_ram_gb: float = 8.0,
        est_disk_mb: int = 900,
        description: str = "User-added Hugging Face model quantized locally via MLX.",
    ) -> ModelSpec:
        clean_id = model_id.strip().lower()
        clean_repo = hf_repo.strip()
        if not _VALID_SLUG_RE.match(clean_id):
            raise ValueError("Model ID must be lowercase alphanumeric/.-_ (2-64 chars).")
        if clean_id in LEGACY_ALIASES or any(m.id == clean_id for m in BUILTIN_MODELS):
            raise ValueError(f"Model ID '{clean_id}' conflicts with a built-in model.")
        if not _VALID_HF_REPO_RE.match(clean_repo):
            raise ValueError("Hugging Face repo must look like 'owner/model-name'.")

        clean_bits = 8 if int(bits) == 8 else 4
        clean_ram = max(2.0, min(128.0, float(min_ram_gb)))
        tier = "light" if clean_ram <= 4 else "balanced" if clean_ram <= 8 else "pro"
        spec = ModelSpec(
            id=clean_id,
            name=name.strip() or clean_id,
            hf_repo=clean_repo,
            bits=clean_bits,
            est_disk_mb=max(100, int(est_disk_mb)),
            min_ram_gb=clean_ram,
            tier=tier,
            description=description.strip() or "Custom MLX model.",
            custom=True,
        )
        custom_list = [c for c in self._load_custom() if c.id != clean_id]
        custom_list.append(spec)
        self._save_custom(custom_list)
        return spec

    def remove_custom_model(self, model_id: str) -> bool:
        custom_list = self._load_custom()
        filtered = [c for c in custom_list if c.id != model_id]
        if len(filtered) == len(custom_list):
            return False
        self._save_custom(filtered)
        return True

    def model_dir(self, model_id: str, models_root: Path) -> Path:
        if not self.is_known_id(model_id):
            return Path(models_root) / "qwen2.5-0.5b-4bit"
        canonical = resolve_model_id(model_id)
        return Path(models_root) / canonical

    def is_installed(self, model_id: str, models_root: Path) -> bool:
        if not self.is_known_id(model_id):
            return False
        return (self.model_dir(model_id, models_root) / "config.json").exists()
