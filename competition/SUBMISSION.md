# Reusing the causal loss owner in Qwen3 LoRA training

Team lead: @pzheng460 · `opt-hf` · `sft-step-time`

On one H200 with `Qwen/Qwen3-4B-Instruct-2507`, the official noise-adjusted geometric mean was 9,677.9 tokens/s/GPU on Halo and 9,791.2 on this candidate (+1.17%). The unchanged reference row trained the same data for 100 steps, seed 42, three launches per side. [Reference result](opt_hf_h200_short_v2_result.json).

The previous version recursively unwrapped the PEFT and Qwen module trees to find the loss function at each microbatch. A separate 25-step training profile on the same machine measured 23.04 ms at 1K × 1 and 22.73 ms at 2K × 1 per lookup (medians after the first five steps). The same object was returned every time. The trainer now reuses that owner while the model wrapper identity stays the same. The output head projects supervised rows, computes BF16 FlashAttention cross-entropy, and supplies logits for entropy and accuracy. [Per-step profile](experiments/supervised_head/short_h200_profiles.json).

The candidate matched the first version’s peak allocation at all 12 points. An independent six-launch H200 diagnostic reproduced the residual 2K × 1 slowdown. Per-step medians put the extra time in the forward and backward stages. Gradient clipping and optimizer time were similar.

| Sequence × batch | Base tokens/s | Candidate tokens/s | Change | Base GiB | Candidate GiB |
|---|---:|---:|---:|---:|---:|
| 1024x1 | 2,732 | 2,715 | -0.61% | 9.35 | 9.02 |
| 1024x32 | 16,171 | 16,635 | +2.87% | 42.05 | 29.38 |
| 2048x1 | 5,475 | 5,306 | -3.09% | 10.40 | 9.74 |
| 2048x32 | 15,940 | 16,365 | +2.66% | 75.81 | 49.91 |
| 4096x1 | 10,749 | 10,915 | +1.55% | 12.52 | 11.13 |
| 4096x16 | 14,883 | 15,203 | +2.15% | 75.81 | 50.26 |
| 8192x1 | 12,198 | 12,411 | +1.75% | 16.74 | 13.94 |
| 8192x8 | 13,199 | 13,459 | +1.97% | 75.82 | 50.75 |
| 16384x1 | 10,462 | 10,625 | +1.55% | 25.18 | 19.42 |
| 16384x4 | 10,738 | 10,911 | +1.61% | 75.82 | 51.41 |
| 32768x1 | 7,740 | 7,843 | +1.33% | 42.07 | 29.92 |
| 32768x2 | 7,819 | 7,928 | +1.39% | 75.83 | 50.71 |

## Reproduce

```bash
env HALO_QWEN3_FLASH_CE=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

Allow 3 minutes for a cold reproduction. The complete reference job used the unmodified kit with the base commit in the manifest. The supported path is single-GPU BF16 Qwen3 SFT with finite logits. The scored code is `0e5a9dcdb48f434bede196a8439ced6e8f9d7289` on the public submission branch `codex/opt-hf`. [Public report](https://huggingface.co/spaces/RainXD/halo-qwen3-supervised-head) · [H200 job](https://huggingface.co/jobs/RainXD/6b117608eac0109646ac0896) · [FlashAttention cross-entropy](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post1/flash_attn/ops/triton/cross_entropy.py).

## Acknowledgment

Rules read and accepted by: @pzheng460, 2026-12-02
