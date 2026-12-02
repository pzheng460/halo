# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: sft-step-time
- Reference row: qwen3-4b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @pzheng460
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

This branch targets the speed and peak GPU memory of LoRA supervised fine-tuning. It starts with the official reference workload on one H100, using the pinned UltraChat training split and the reference configuration.

## Result

The second baseline launch reached 1953.85 tokens/s/GPU and 9.35 GiB of peak allocated GPU memory. The run records include the batch digests, losses and reference kit file hashes. [Baseline measurements](opt_hf_baseline.json)

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The measurements cover the base commit at one sequence length and batch size. A speedup or memory saving requires a comparison with optimized code.

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pzheng460, 2026-12-02
