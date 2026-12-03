# Qwen3-4B LoRA SFT output projection

Team lead: @pzheng460 · `opt-hf` · `sft-step-time`

The candidate on the private branch `codex/short-v2` reuses the Qwen3 causal model that owns the loss while the trainer receives the same model wrapper. The first version recursively visited the PEFT and transformer module trees on every microbatch. The candidate retains supervised-token projection, FlashAttention cross-entropy, and Halo training metrics.

The official single-H200 comparison with `a7d02b5d` uses the `qwen3-4b-sft-lora-1gpu` row and `Qwen/Qwen3-4B-Instruct-2507`. The current public submission is [version one](https://github.com/pzheng460/halo/tree/36cc0d905d56e82c64bd7d7328780fad80ac71db), on `codex/opt-hf`. Its measured result is archived in `competition/opt_hf_h200_result.json`. This candidate is under evaluation.

## Reproduce

```bash
HALO_QWEN3_FLASH_CE=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

## Acknowledgment

Rules read and accepted by: @pzheng460, 2026-12-02
