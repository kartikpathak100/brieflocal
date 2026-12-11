"""Zero-config per-device hardware profiling across macOS, Linux, and Windows."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from dataclasses import dataclass

from brieflocal.model_registry import resolve_model_id


@dataclass
class HardwareProfile:
    chip: str
    ram_gb: float
    on_ac_power: bool
    battery_pct: int | None
    is_apple_silicon: bool
    cpu_cores: int = 8
    os_name: str = "Darwin"
    device_tier: str = "pro_16gb"  # "compact_8gb", "pro_16gb", "workstation_24gb"


@dataclass
class TunedPlan:
    llm_variant: str
    stt_model: str
    max_input_chars: int
    defer_heavy_jobs: bool
    reason: str
    cpu_threads: int = 4


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def _tier_for_ram(ram_gb: float) -> str:
    if ram_gb >= 24.0:
        return "workstation_24gb"
    if ram_gb >= 12.0:
        return "pro_16gb"
    return "compact_8gb"


def detect_hardware() -> HardwareProfile:
    """Detect RAM, CPU/chip, core count, OS, and battery state without failing in sandboxes."""
    sys_name = platform.system()
    cores = os.cpu_count() or 4
    ram_gb = 8.0
    chip = platform.processor() or platform.machine() or "CPU"
    on_ac = True
    battery_pct: int | None = None

    if sys_name == "Darwin":
        mem = _run(["/usr/sbin/sysctl", "-n", "hw.memsize"])
        if mem.isdigit():
            ram_gb = round(int(mem) / 1024**3, 1)
        chip = _run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]) or chip
        batt = _run(["/usr/bin/pmset", "-g", "batt"])
        on_ac = "AC Power" in batt or not batt
        m = re.search(r"(\d+)%", batt)
        battery_pct = int(m.group(1)) if m else None
    elif sys_name == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = round(kb / (1024 * 1024), 1)
                        break
        except OSError:
            pass

    return HardwareProfile(
        chip=chip,
        ram_gb=ram_gb,
        on_ac_power=on_ac,
        battery_pct=battery_pct,
        is_apple_silicon=platform.machine() == "arm64" and sys_name == "Darwin",
        cpu_cores=cores,
        os_name=sys_name,
        device_tier=_tier_for_ram(ram_gb),
    )


def _pick_first_available(preferred: list[str], available: list[str]) -> str:
    avail_canon = {resolve_model_id(a): a for a in available}
    for cand in preferred:
        if cand in available:
            return cand
        canon = resolve_model_id(cand)
        if canon in avail_canon:
            return avail_canon[canon]
    return available[0] if available else preferred[-1]


def tune(hw: HardwareProfile, available_llm: list[str], available_stt: list[str]) -> TunedPlan:
    """Select optimal LLM, Whisper STT, thread count, and context cap for this device."""
    cpu_threads = max(2, min(6, hw.cpu_cores // 2))
    low_batt = (not hw.on_ac_power) and hw.battery_pct is not None and hw.battery_pct < 30

    if low_batt or hw.ram_gb < 12.0:
        pref_llm = ["qwen2.5-0.5b-4bit", "4bit"]
        pref_stt = ["tiny.en", "base.en"]
        chars = 5000
    elif hw.ram_gb >= 24.0:
        pref_llm = ["qwen2.5-3b-brieflocal-4bit", "qwen2.5-3b-4bit", "gemma-2-2b-4bit", "qwen2.5-1.5b-4bit", "8bit", "4bit"]
        pref_stt = ["small.en", "base.en", "tiny.en"]
        chars = 16000
    else:
        pref_llm = ["qwen2.5-3b-brieflocal-4bit", "qwen2.5-3b-4bit", "qwen2.5-1.5b-4bit", "8bit", "qwen2.5-0.5b-8bit", "4bit"]
        pref_stt = ["base.en", "tiny.en"]
        chars = 12000

    llm = _pick_first_available(pref_llm, available_llm)
    stt = _pick_first_available(pref_stt, available_stt)

    reasons = [f"{hw.ram_gb:g} GB RAM", f"{cpu_threads} STT threads"]
    if low_batt:
        reasons.append(f"battery {hw.battery_pct}% (eco mode)")

    return TunedPlan(
        llm_variant=llm,
        stt_model=stt,
        max_input_chars=chars,
        defer_heavy_jobs=low_batt,
        reason=", ".join(reasons),
        cpu_threads=cpu_threads,
    )
