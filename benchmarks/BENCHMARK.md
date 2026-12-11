# BriefLocal Quantization Benchmark (`Qwen/Qwen2.5-0.5B-Instruct`)

- **Generated:** 2026-12-10 20:11 UTC
- **Hardware / Runtime:** Apple Silicon Metal (MLX)
- **Quantization Group Size:** `64` (affine MLX quantization)

| Variant | Precision | Disk Size (MB) | Compression | Peak Metal RAM (MB) | Speed (tok/s) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Original BF16/FP16 | 16-bit | 953.3 | 1.00x | 1071.7 | 71.4 | 1.00x |
| MLX 8-bit (q8) | 8-bit | 511.7 | 1.86x | 651.5 | 114.1 | 1.60x |
| MLX 4-bit (q4) | 4-bit | 276.1 | 3.45x | 416.6 | 137.9 | 1.93x |

## Sample 4-bit Output Preview

```text
- **Legal** will sign SOC2 addendum by Friday.
- **Sarah** will send updated pricing page copy by tomorrow 3pm.
```