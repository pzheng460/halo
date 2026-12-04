# Grouped AdamWBF16 updates on Hopper

Team lead: @pzheng460 · `opt-hf` · `sft-step-time`

This private experiment enables Halo’s existing multi-tensor AdamWBF16 update on Hopper GPUs with an opt-in environment setting. It retains the supervised output projection, BF16 FlashAttention loss and cached loss owner used by the public second version. The targeted comparison uses `Qwen/Qwen3-4B-Instruct-2507` at 2,048 tokens, batch 1, on a single H200.

In the targeted H200 experiment, 2048x1 throughput changed from 6299.05 to 6984.87 tokens/s/GPU relative to upstream Halo (+10.89%). In a separate interleaved comparison on the same card it changed from 6261.80 to 7249.72 against the published version 2 runtime (+15.78%). Each point ran 100 steps three times per arm with seed 42. The official checks passed on each point. All six launches within either comparison trained identical batches in the same order. The three-repeat comparison with version 2 was within its 20.11% noise margin. The 1K control used the same upstream comparison. [Complete point evidence](experiments/hopper_adamw/short_context_h200.json).

| Shape | Comparison | Reference tokens/s | Candidate tokens/s | Change | Noise margin | Reference / candidate GiB |
|---|---|---:|---:|---:|---:|---:|
| 2048x1 | Upstream Halo | 6,299.1 | 6,984.9 | +10.89% | 9.70% | 10.404 / 9.741 |
| 2048x1 | Version 2 | 6,261.8 | 7,249.7 | +15.78% | 20.11% | 9.741 / 9.741 |
| 1024x1 | Upstream Halo | 3,128.0 | 3,602.6 | +15.17% | 4.64% | 9.349 / 9.018 |

In the optimizer-only test, all 504 adapters produced bit-identical parameters and optimizer state. Grouping reduced 504 kernel launches to two. Median optimizer wall time in six interleaved repetitions was 39.79 ms for singleton updates and 4.85 ms for grouped updates. The optimization amortizes host and kernel dispatch overhead across tensors.

An independent H200 crossover cycled through all six orders of upstream, version 2 and the candidate. Each arm ran six times after one discarded warm-up. At 2048x1 the measured candidate throughput was +12.94% relative to upstream Halo (5,363.3 to 6,057.5 tokens/s/GPU, noise margin 4.72%, outside noise) and +11.54% relative to version 2 (5,430.7 to 6,057.5 tokens/s/GPU, noise margin 2.83%, outside noise). Every recorded batch and token count matched. The official checks passed in both comparisons. [Independent job](https://huggingface.co/jobs/RainXD/6b121cab9a452457e1867ded).

## Reproduce

```bash
env HALO_QWEN3_FLASH_CE=1 HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 2048x1
```

For the direct comparison with version 2, use the same environment flags with `compare.py run qwen3-4b-sft-lora-1gpu --base 0e5a9dcdb48f434bede196a8439ced6e8f9d7289 --points 2048x1 --repeats 3`. To compare with upstream, set the base to `a7d02b5d56f41fd53ab51a26f8fa7770c5405388`. The evidence file includes the order and unrounded results of the independent six-repeat experiment. The twelve-point aggregate is available for version 2.

The public submission is [version 2 on `codex/opt-hf`](https://github.com/pzheng460/halo/tree/9a3a90fefba5a6473d4a1aafebbc4d7a4a43ea95). Its complete H200 measurements are archived in `competition/opt_hf_h200_short_v2_result.json`.

## Acknowledgment

Rules read and accepted by: @pzheng460, 2026-12-02
