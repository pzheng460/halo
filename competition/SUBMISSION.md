# Grouped AdamWBF16 updates on Hopper

Team lead: @pzheng460 · `opt-hf` · `sft-step-time`

This private experiment enables Halo’s existing multi-tensor AdamWBF16 update on Hopper GPUs with an opt-in environment setting. It retains the supervised output projection, BF16 FlashAttention loss and cached loss owner used by the public second version. The targeted comparison uses `Qwen/Qwen3-4B-Instruct-2507` at 2,048 tokens, batch 1, on a single H200.

## Reproduce

```bash
env HALO_QWEN3_FLASH_CE=1 HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 2048x1
```

The public submission is [version 2 on `codex/opt-hf`](https://github.com/pzheng460/halo/tree/9a3a90fefba5a6473d4a1aafebbc4d7a4a43ea95). Its complete H200 measurements are archived in `competition/opt_hf_h200_short_v2_result.json`.

## Acknowledgment

Rules read and accepted by: @pzheng460, 2026-12-02
