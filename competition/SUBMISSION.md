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

The transformer keeps each full UltraChat sequence and its attention mask. At the vocabulary projection, the trainer gathers the hidden states that predict supervised tokens from all examples into one sequence. A single final position preserves Qwen's causal label shift. Examples with different response lengths can share a batch without padding their projected outputs.

## Result

The second 100-step baseline launch reached 1953.85 tokens/s/GPU and 9.35 GiB of peak allocated GPU memory. [Baseline measurements](opt_hf_baseline.json)

In a separate 16-step pilot on one H100, each version ran three times with batch size 1 and seed 42. Rates are medians. Memory is the maximum allocated across repeats.

| Sequence length | Original tokens/s/GPU | Pilot tokens/s/GPU | Original peak GiB | Pilot peak GiB |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 2760 | 2716 | 9.35 | 9.29 |
| 8192 | 11526 | 11665 | 16.74 | 15.95 |

At both lengths, the versions trained on the same batches, passed the reference loss tolerances over the pilot steps, and fell within the reference throughput noise bands. [Paired measurements](experiments/supervised_head/measurements.json)

The standalone trainer reproduced the predicted reduction at the output of the vocabulary projection on the same training batches. [Per-step H100 tensor shapes, dtypes and bytes](experiments/supervised_head/projection_window.json)

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

Run the paired pilot from the checkout root on the Halo image.

```bash
python competition/experiments/supervised_head/run_probe.py --root /tmp/halo-supervised-head
```

To train with the compact output head directly, pass a Halo recipe to the training module.

```bash
python -m competition.experiments.supervised_head.train \
  examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml \
  --per_device_train_batch_size=1 --train_on_completions_only=true --report_to=none
```

Verify the model estimates and the per-step H100 output shapes against the saved measurements.

```bash
lean --run competition/experiments/supervised_head/Performance.lean
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The opt-in trainer supports single-GPU Qwen3 next-token training with multiple examples per batch. Full-length paired runs and the remaining required sequence lengths and batch sizes are pending.

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pzheng460, 2026-12-02
