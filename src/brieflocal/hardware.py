"""Zero-config hardware profiling: picks Whisper/LLM variants that fit RAM and power state."""

from __future__ import annotations

import platform
import re
import subprocess
from dataclasses import dataclass


@dataclass
class HardwareProfile:
    chip: str
    ram_gb: float
    on_ac_power: bool
    battery_pct: int | None
    is_apple_silicon: bool


@dataclass
class TunedPlan:
    llm_variant: str  # "4bit" | "8bit"
    stt_model: str  # "tiny.en" | "base.en" | "small.en"
    max_input_chars: int
    defer_heavy_jobs: bool
    reason: str


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def detect_hardware() -> HardwareProfile:
    mem = _run(["/usr/sbin/sysctl", "-n", "hw.memsize"])
    ram_gb = round(int(mem) / 1024**3, 1) if mem.isdigit() else 8.0
    chip = _run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "unknown"
    batt = _run(["/usr/bin/pmset", "-g", "batt"])
    on_ac = "AC Power" in batt or not batt
    m = re.search(r"(\d+)%", batt)
    return HardwareProfile(
        chip=chip, ram_gb=ram_gb, on_ac_power=on_ac,
        battery_pct=int(m.group(1)) if m else None,
        is_apple_silicon=platform.machine() == "arm64" and platform.system() == "Darwin",
    )


def tune(hw: HardwareProfile, available_llm: list[str], available_stt: list[str]) -> TunedPlan:
    """Pick the best models that fit comfortably; never exceed ~40% of RAM."""
    if hw.ram_gb >= 16:
        llm, stt, chars = "8bit", "base.en", 12000
    elif hw.ram_gb >= 12:
        llm, stt, chars = "8bit", "base.en", 8000
    else:
        llm, stt, chars = "4bit", "tiny.en", 5000
    reasons = [f"{hw.ram_gb:g} GB RAM"]
    low_batt = (not hw.on_ac_power) and hw.battery_pct is not None and hw.battery_pct < 30
    if low_batt:
        llm, stt = "4bit", "tiny.en"
        reasons.append(f"battery {hw.battery_pct}% (lightest models)")
    if llm not in available_llm and available_llm:
        llm = available_llm[0]
    if stt not in available_stt and available_stt:
        stt = "tiny.en" if "tiny.en" in available_stt else available_stt[0]
    return TunedPlan(llm_variant=llm, stt_model=stt, max_input_chars=chars,
                     defer_heavy_jobs=low_batt, reason=", ".join(reasons))
