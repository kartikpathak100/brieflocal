"""Tests verifying local MLX quantization artifacts and benchmark metrics."""

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "benchmarks" / "quantization_report.json"


def test_quantization_report_and_compression_ratios() -> None:
    assert REPORT_PATH.exists(), "Run `uv run python src/brieflocal/quantize.py` first."
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    results = report["results"]
    by_bits = {int(row["bits"]): row for row in results}

    assert 4 in by_bits and 8 in by_bits
    q4 = by_bits[4]
    q8 = by_bits[8]

    assert q4["disk_size_mb"] > 0
    assert q4["disk_size_mb"] < q8["disk_size_mb"]
    assert q4["tokens_per_sec"] > 0
    assert q8["tokens_per_sec"] > 0

    if 16 in by_bits:
        fp16 = by_bits[16]
        assert q8["disk_size_mb"] < fp16["disk_size_mb"]
        assert q4["compression_ratio"] >= 2.0
