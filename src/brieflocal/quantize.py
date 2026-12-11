"""Local Apple MLX quantization and benchmarking pipeline for BriefLocal."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

DEFAULT_HF_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BENCHMARK_PROMPT_TEXT = (
    "Meeting notes - Q3 API launch:\n"
    "- Priya confirmed auth service passes load tests at 12k RPS, ready for Tuesday.\n"
    "- Legal still needs SOC2 addendum signed by Acme Corp before Friday.\n"
    "- Marcus wants to cut legacy CSV importer from v1.0 to save 2 weeks.\n"
    "- Sarah will send updated pricing page copy by tomorrow 3pm."
)


def directory_size_mb(path: Path) -> float:
    """Compute total disk size in MB for a directory, resolving symlinks cleanly."""
    if not path.exists():
        return 0.0
    total_bytes = 0
    seen_inodes: set[tuple[int, int]] = set()
    for item in path.rglob("*"):
        if item.is_file():
            resolved = item.resolve()
            stat = resolved.stat()
            inode_key = (stat.st_dev, stat.st_ino)
            if inode_key not in seen_inodes:
                seen_inodes.add(inode_key)
                total_bytes += stat.st_size
    return round(total_bytes / (1024 * 1024), 2)


def _hf_cache_size_mb(hf_repo: str) -> float:
    """Measure local Hugging Face Hub snapshot size for a downloaded repo."""
    try:
        from huggingface_hub import constants

        repo_dir = Path(constants.HF_HUB_CACHE) / f"models--{hf_repo.replace('/', '--')}"
        snapshots_dir = repo_dir / "snapshots"
        if snapshots_dir.exists():
            snap_dirs = [d for d in snapshots_dir.iterdir() if d.is_dir()]
            if snap_dirs:
                latest = max(snap_dirs, key=lambda d: d.stat().st_mtime)
                size = directory_size_mb(latest)
                if size > 0:
                    return size
        blobs_dir = repo_dir / "blobs"
        if blobs_dir.exists():
            return directory_size_mb(blobs_dir)
    except Exception:
        pass
    return 0.0


def quantize_model(
    hf_model: str,
    output_dir: Path,
    bits: int = 4,
    group_size: int = 64,
    force: bool = False,
) -> Path:
    """Quantize a Hugging Face model locally into Apple MLX weights."""
    from mlx_lm import convert

    output_dir = Path(output_dir)
    if force and output_dir.exists():
        shutil.rmtree(output_dir)

    if (output_dir / "config.json").exists():
        return output_dir

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    prev_hf = os.environ.pop("HF_HUB_OFFLINE", None)
    prev_tr = os.environ.pop("TRANSFORMERS_OFFLINE", None)
    try:
        convert(
            hf_path=hf_model,
            mlx_path=str(output_dir),
            quantize=True,
            q_group_size=group_size,
            q_bits=bits,
            q_mode="affine",
        )
    finally:
        if prev_hf is not None:
            os.environ["HF_HUB_OFFLINE"] = prev_hf
        if prev_tr is not None:
            os.environ["TRANSFORMERS_OFFLINE"] = prev_tr
    return output_dir


def install_and_quantize_spec(spec: Any, models_dir: Path, group_size: int = 64) -> Path:
    """Install pre-quantized MLX repo (when available) or quantize HF weights locally."""
    target = Path(models_dir) / spec.id
    if (target / "config.json").exists():
        return target
    mlx_repo = getattr(spec, "mlx_repo", "")
    if mlx_repo:
        target.mkdir(parents=True, exist_ok=True)
        prev_hf = os.environ.pop("HF_HUB_OFFLINE", None)
        prev_tr = os.environ.pop("TRANSFORMERS_OFFLINE", None)
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=mlx_repo, local_dir=str(target))
            return target
        finally:
            if prev_hf is not None:
                os.environ["HF_HUB_OFFLINE"] = prev_hf
            if prev_tr is not None:
                os.environ["TRANSFORMERS_OFFLINE"] = prev_tr
    return quantize_model(
        hf_model=spec.hf_repo,
        output_dir=target,
        bits=int(spec.bits),
        group_size=group_size,
        force=False,
    )


def _build_chat_prompt(tokenizer: Any, user_content: str) -> str:
    from brieflocal.llm_engine import LocalLLMEngine

    messages = LocalLLMEngine.build_prompt_messages(user_content, "executive_recap")
    if hasattr(tokenizer, "apply_chat_template"):
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return user_content


def benchmark_model(
    model_ref: str,
    label: str,
    bits: int,
    prompt_text: str = BENCHMARK_PROMPT_TEXT,
    max_tokens: int = 120,
) -> dict[str, Any]:
    """Load an MLX or HF model, run deterministic generation, and record telemetry."""
    import mlx.core as mx
    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    mx.clear_cache()
    mx.reset_peak_memory()

    load_t0 = time.perf_counter()
    model, tokenizer = load(model_ref)
    load_time_sec = round(time.perf_counter() - load_t0, 3)

    formatted_prompt = _build_chat_prompt(tokenizer, prompt_text)
    sampler = make_sampler(temp=0.0)

    # Short warmup so Metal shader compilation does not skew generation TPS
    _ = generate(
        model,
        tokenizer,
        prompt=formatted_prompt,
        max_tokens=8,
        sampler=sampler,
        verbose=False,
    )

    mx.reset_peak_memory()
    gen_t0 = time.perf_counter()
    output_text = generate(
        model,
        tokenizer,
        prompt=formatted_prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )
    gen_time_sec = max(0.001, time.perf_counter() - gen_t0)

    output_tokens = len(tokenizer.encode(output_text))
    tokens_per_sec = round(output_tokens / gen_time_sec, 2)
    peak_memory_mb = round(mx.get_peak_memory() / (1024 * 1024), 2)

    ref_path = Path(model_ref)
    disk_size_mb = (
        directory_size_mb(ref_path) if ref_path.exists() else _hf_cache_size_mb(model_ref)
    )

    del model
    del tokenizer
    gc.collect()
    mx.clear_cache()

    return {
        "label": label,
        "model_ref": model_ref,
        "bits": bits,
        "disk_size_mb": disk_size_mb,
        "load_time_sec": load_time_sec,
        "gen_time_sec": round(gen_time_sec, 3),
        "output_tokens": output_tokens,
        "tokens_per_sec": tokens_per_sec,
        "peak_memory_mb": peak_memory_mb,
        "sample_output_preview": output_text.strip()[:360],
    }


def format_benchmark_markdown(report: dict[str, Any]) -> str:
    """Format the quantization report as a clean GitHub-ready Markdown table."""
    lines = [
        f"# BriefLocal Quantization Benchmark (`{report['hf_model']}`)",
        "",
        f"- **Generated:** {report['generated_at_utc']}",
        f"- **Hardware / Runtime:** {report['runtime']}",
        f"- **Quantization Group Size:** `{report['group_size']}` (affine MLX quantization)",
        "",
        "| Variant | Precision | Disk Size (MB) | Compression | Peak Metal RAM (MB) | Speed (tok/s) | Speedup |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report["results"]:
        comp = f"{row['compression_ratio']:.2f}x" if row.get("compression_ratio") else "1.00x"
        spd = f"{row['speedup_vs_fp16']:.2f}x" if row.get("speedup_vs_fp16") else "1.00x"
        lines.append(
            f"| {row['label']} | {row['bits']}-bit | {row['disk_size_mb']:.1f} | {comp} | "
            f"{row['peak_memory_mb']:.1f} | {row['tokens_per_sec']:.1f} | {spd} |"
        )
    lines.extend(["", "## Sample 4-bit Output Preview", "", "```text"])
    q4_rows = [r for r in report["results"] if r["bits"] == 4]
    if q4_rows:
        lines.append(q4_rows[0]["sample_output_preview"])
    lines.append("```")
    return "\n".join(lines)


def run_quantization_suite(
    hf_model: str = DEFAULT_HF_MODEL,
    project_root: Path | None = None,
    group_size: int = 64,
    force: bool = False,
    skip_fp16: bool = False,
) -> dict[str, Any]:
    """Quantize hf_model to 8-bit & 4-bit locally, benchmark all variants, and write reports."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    models_dir = root / "models"
    benchmarks_dir = root / "benchmarks"
    benchmarks_dir.mkdir(parents=True, exist_ok=True)

    q8_dir = models_dir / "qwen2.5-0.5b-8bit"
    q4_dir = models_dir / "qwen2.5-0.5b-4bit"

    print(f"[1/4] Quantizing {hf_model} -> 8-bit MLX ({q8_dir})...")
    quantize_model(hf_model, q8_dir, bits=8, group_size=group_size, force=force)

    print(f"[2/4] Quantizing {hf_model} -> 4-bit MLX ({q4_dir})...")
    quantize_model(hf_model, q4_dir, bits=4, group_size=group_size, force=force)

    results: list[dict[str, Any]] = []
    if not skip_fp16:
        print(f"[3/4] Benchmarking baseline BF16/FP16 ({hf_model})...")
        results.append(benchmark_model(hf_model, "Original BF16/FP16", bits=16))

    print("[4/4] Benchmarking 8-bit & 4-bit MLX models...")
    q8_row = benchmark_model(str(q8_dir), "MLX 8-bit (q8)", bits=8)
    q8_row["model_ref"] = "models/qwen2.5-0.5b-8bit"
    results.append(q8_row)

    q4_row = benchmark_model(str(q4_dir), "MLX 4-bit (q4)", bits=4)
    q4_row["model_ref"] = "models/qwen2.5-0.5b-4bit"
    results.append(q4_row)

    baseline = results[0]
    base_disk = max(0.1, float(baseline["disk_size_mb"]))
    base_tps = max(0.1, float(baseline["tokens_per_sec"]))
    for row in results:
        row["compression_ratio"] = round(base_disk / max(0.1, float(row["disk_size_mb"])), 2)
        row["speedup_vs_fp16"] = round(float(row["tokens_per_sec"]) / base_tps, 2)

    report = {
        "hf_model": hf_model,
        "group_size": group_size,
        "runtime": "Apple Silicon Metal (MLX)",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "results": results,
    }

    report_json = benchmarks_dir / "quantization_report.json"
    report_md = benchmarks_dir / "BENCHMARK.md"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_md.write_text(format_benchmark_markdown(report), encoding="utf-8")
    print(f"Saved reports to {report_json} and {report_md}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and benchmark a light LLM via Apple MLX.")
    parser.add_argument("--model", default=DEFAULT_HF_MODEL, help="Hugging Face model repo ID")
    parser.add_argument("--name", default="", help="Optional single-model output folder under models/")
    parser.add_argument("--bits", type=int, default=4, choices=[4, 8], help="Quantization bits when --name is set")
    parser.add_argument("--group-size", type=int, default=64, help="Quantization group size")
    parser.add_argument("--force", action="store_true", help="Re-quantize even if local weights exist")
    parser.add_argument("--skip-fp16", action="store_true", help="Skip baseline BF16/FP16 benchmark")
    args = parser.parse_args()

    if args.name:
        root = Path(__file__).resolve().parents[2]
        out_dir = root / "models" / args.name
        quantize_model(args.model, out_dir, bits=args.bits, group_size=args.group_size, force=args.force)
        print(f"Quantized {args.model} ({args.bits}-bit) -> {out_dir}")
        return

    run_quantization_suite(
        hf_model=args.model,
        group_size=args.group_size,
        force=args.force,
        skip_fp16=args.skip_fp16,
    )


if __name__ == "__main__":
    main()
