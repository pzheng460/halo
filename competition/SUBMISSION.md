# Grouped BF16 AdamW for Qwen3-4B LoRA on H200

Team lead: @pzheng460 · `opt-hf` · `sft-step-time`

On a single H200, the official noise-adjusted throughput rose from 9,670.9 to 10,220.9 tokens/s/GPU (+5.69% against upstream). At 12 of 12 points, the median throughput difference exceeded the reference noise band. The highest peak allocation across the grid was 75.828 GiB for upstream, 51.411 GiB for v2 and 51.411 GiB for v3. [Complete official result](opt_hf_h200_v3_result.json).

| Official H200 run | Upstream baseline, tokens/s/GPU | Noise-adjusted candidate, tokens/s/GPU | Gain vs own baseline |
|---|---:|---:|---:|
| v2 | 9,677.9 | 9,791.2 | +1.17% |
| v3 | 9,670.9 | 10,220.9 | +5.69% |

Each full job measured its own upstream baseline. Dividing v3’s adjusted speedup by v2’s gives +4.46% across jobs, a change of +4.52 percentage points in the gain over upstream. The separate, directly interleaved 2K × 1 comparison measured 5,430.7 tokens/s/GPU for v2 and 6,057.5 for v3 (+11.54%, noise margin 2.83%). [Version 2 official result](opt_hf_h200_short_v2_result.json). [Independent crossover and optimizer data](experiments/hopper_adamw/short_context_h200.json).

## Implementation

V3 groups up to 256 compatible LoRA parameter tensors per AdamWBF16 kernel launch. In an optimizer-only H200 test, 504 adapter tensors produced identical parameter and optimizer state. The kernel count fell from 504 to 2, with median optimizer wall time falling from 39.79 to 4.85 ms. The output head uses v2’s supervised-position projection, cached loss owner and BF16 FlashAttention cross-entropy.

## Official results by shape

Rates are median tokens/s/GPU for the upstream and v3 arms of the same job. Bracketed changes inside the noise band count as a factor of 1.0 in the aggregate. Peaks are the maximum GPU memory allocated in GiB across each arm’s three repeats. The v2 peak comes from its earlier full run.

| Sequence × batch | Upstream rate | V3 rate | Raw change | Noise margin | Upstream GiB | V2 GiB | V3 GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 × 1 | 2,678.2 | 3,109.8 | +16.11% | 4.94% | 9.349 | 9.018 | 9.018 |
| 1024 × 32 | 16,179.3 | 16,766.8 | +3.63% | 1.00% | 42.053 | 29.378 | 29.378 |
| 2048 × 1 | 5,484.2 | 6,240.4 | +13.79% | 2.01% | 10.404 | 9.741 | 9.741 |
| 2048 × 32 | 15,970.7 | 16,512.3 | +3.39% | 1.00% | 75.813 | 49.907 | 49.907 |
| 4096 × 1 | 10,744.1 | 12,358.1 | +15.02% | 5.89% | 12.515 | 11.131 | 11.131 |
| 4096 × 16 | 14,893.2 | 15,329.0 | +2.93% | 1.00% | 75.814 | 50.261 | 50.261 |
| 8192 × 1 | 12,138.9 | 12,709.3 | +4.70% | 1.00% | 16.737 | 13.945 | 13.945 |
| 8192 × 8 | 13,231.8 | 13,569.4 | +2.55% | 1.00% | 75.816 | 50.751 | 50.751 |
| 16384 × 1 | 10,484.2 | 10,777.6 | +2.80% | 1.40% | 25.181 | 19.418 | 19.418 |
| 16384 × 4 | 10,730.8 | 10,934.2 | +1.90% | 1.00% | 75.820 | 51.411 | 51.411 |
| 32768 × 1 | 7,766.0 | 7,892.6 | +1.63% | 1.00% | 42.068 | 29.921 | 29.921 |
| 32768 × 2 | 7,852.9 | 7,961.3 | +1.38% | 1.00% | 75.828 | 50.707 | 50.707 |

Peak allocation was 3.53% to 34.17% lower than upstream across these shapes. The largest per-shape change from v2 was 0.0000 GiB.

## Reproduce

```bash
env HALO_QWEN3_FLASH_CE=1 HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 2048x1
```

The public submission branch is `codex/opt-hf`. The scored training code is `20a17d5fa1409adc1ae91f297d125184121a8bac` and the upstream baseline is `a7d02b5d56f41fd53ab51a26f8fa7770c5405388`. The official reference row uses `Qwen/Qwen3-4B-Instruct-2507`, the pinned UltraChat training split, 100 optimizer steps, seed 42 and three interleaved repeats per arm. Cold 2048 × 1 reproduction took 163.1 seconds on upstream and 162.3 seconds on v3.

```bash
python scripts/benchmarks/reference/compare.py data qwen3-4b-sft-lora-1gpu
env HALO_QWEN3_FLASH_CE=1 HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR=1 python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-lora-1gpu --base a7d02b5d56f41fd53ab51a26f8fa7770c5405388 --repeats 3
```

## Platforms used

Hugging Face Jobs provided one H200 for the official 12-point sweep and the cold reproduction runs (job `6b12791eeac0109646adb3c8`). The public Hugging Face Space hosts the report. [Public report](https://huggingface.co/spaces/RainXD/halo-qwen3-supervised-head) · [FlashAttention cross-entropy](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post1/flash_attn/ops/triton/cross_entropy.py).

## Acknowledgment

Rules read and accepted by: @pzheng460, 2026-12-02
