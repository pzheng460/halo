# Qwen3-4B LoRA SFT output-layer memory

Team lead: @pzheng460 · `opt-hf` · `sft-step-time` · Public branch `codex/opt-hf` · Best-use tracks: none

We measured `Qwen/Qwen3-4B-Instruct-2507` with `qwen3-4b-sft-lora-1gpu`. The transformer processes the full conversation. Before the output projection, the trainer gathers the hidden states that predict supervised tokens. A FlashAttention cross-entropy kernel reads their BF16 scores directly, while preserving the scores for Halo’s training metrics.

On one H200, the official noise-adjusted geometric mean went from 9,687 to 9,655 tokens/s/GPU (-0.33%). Each side ran 100 steps three times with seed 42. The table gives the measured median throughput and peak allocated memory. [Official result](opt_hf_h200_result.json) · [Writeup](https://huggingface.co/spaces/RainXD/halo-qwen3-supervised-head)

| Sequence × batch | Base tokens/s | Candidate tokens/s | Base / candidate GiB |
|---|---:|---:|---:|
| 1024 × 1 | 2,621 | 2,474 | 9.35 / 9.02 |
| 1024 × 32 (max) | 16,372 | 16,669 | 42.05 / 29.38 |
| 2048 × 1 | 5,391 | 4,992 | 10.40 / 9.74 |
| 2048 × 32 (max) | 16,094 | 16,429 | 75.81 / 49.91 |
| 4096 × 1 | 10,408 | 9,992 | 12.52 / 11.13 |
| 4096 × 16 (max) | 15,079 | 15,371 | 75.81 / 50.26 |
| 8192 × 1 | 12,248 | 12,154 | 16.74 / 13.94 |
| 8192 × 8 (max) | 13,351 | 13,554 | 75.82 / 50.75 |
| 16384 × 1 | 10,574 | 10,593 | 25.18 / 19.42 |
| 16384 × 4 (max) | 10,888 | 11,006 | 75.82 / 51.41 |
| 32768 × 1 | 7,843 | 7,908 | 42.07 / 29.92 |
| 32768 × 2 (max) | 7,917 | 8,002 | 75.83 / 50.71 |

## Reproduce

```bash
env HALO_QWEN3_FLASH_CE=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

Allow 3 minutes for one cold launch on one H200. The full sweep uses `compare.py run` with the manifest’s base commit. The opt-in path covers single-GPU BF16 Qwen3 training with finite logits. Ignored positions that already contain NaN can produce different gradients. The kernel comes from [Dao-AILab’s FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post1/flash_attn/ops/triton/cross_entropy.py).

## Acknowledgment

Rules read and accepted by: @pzheng460, 2026-12-02
