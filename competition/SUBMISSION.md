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

The tiled trainer also computes the native cross-entropy in blocks of 1024 token rows and recomputes each block during backward. It shifts labels once and normalizes by the supervised count for the entire batch. Halo still receives the original BF16 output scores for accuracy and entropy.

The FlashAttention variant scores the same BF16 predictions directly. Its forward pass retains one FP32 log-sum-exp per row. Its backward pass uses those values and writes gradients separately, so Halo can read the original scores.

## Result

The second 100-step baseline launch reached 1953.85 tokens/s/GPU and 9.35 GiB of peak allocated GPU memory. [Baseline measurements](opt_hf_baseline.json)

Both versions ran on the same H100 within each pilot, with seed 42. Rates are medians across repeats, measured from step 6. Memory is the maximum allocated across repeats.

| Length × batch | Steps | Repeats per version | Original tokens/s | Compact tokens/s | Original GiB | Compact GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 × 1 | 16 | 3 | 2760 | 2716 | 9.35 | 9.29 |
| 8192 × 1 | 16 | 3 | 11526 | 11665 | 16.74 | 15.95 |
| 16384 × 1 | 10 | 2 | 9812 | 9875 | 25.18 | 23.13 |
| 16384 × 4 | 10 | 2 | 10153 | 10247 | 75.82 | 65.80 |
| 32768 × 1 | 10 | 2 | 7410 | 7500 | 42.07 | 37.80 |
| 32768 × 2 | 10 | 2 | 7569 | 7614 | 75.83 | 65.88 |

The versions trained on identical batches and passed the reference loss checks at every point. The two short lengths fell within the throughput noise bands. At both long lengths, both versions trained at the reference row's batch cap. [Short-context trials](experiments/supervised_head/measurements.json) · [Long-context trials](experiments/supervised_head/long_context.json)

On a second H100, each variant ran once for eight steps. At 16384 × 4 the original used 75.82 GiB and the tiled version used 50.57 GiB. Throughput over steps 6–8 was 10197 and 10103 tokens/s, respectively. The same batches passed the loss, entropy and accuracy tolerance checks. The larger exploratory batches exceed the reference cap of 65536 input tokens per step. [Capacity trials](experiments/supervised_head/capacity_boundary.json)

| Length × batch | Original GiB | Compact GiB | Compact + tiled GiB |
| --- | ---: | ---: | ---: |
| 16384 × 5 | OOM | 78.34 | 59.84 |
| 32768 × 3 | OOM | OOM | 70.01 |

At 16384 × 5 compact and tiled reached 10273 and 10083 tokens/s. At 32768 × 3 tiled completed all eight steps at 7524 tokens/s. The baseline ran out of memory at both shapes, so a baseline loss comparison is available only at 16384 × 4 in this pilot.

The standalone trainer reproduced the predicted reduction at the output of the vocabulary projection on the same training batches. [Per-step H100 tensor shapes, dtypes and bytes](experiments/supervised_head/projection_window.json)

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
env HALO_QWEN3_FLASH_CE=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

Run the paired pilot from the checkout root on the Halo image.

```bash
python competition/experiments/supervised_head/run_probe.py --root /tmp/halo-supervised-head
```

To train with the compact output head directly, pass a Halo recipe to the training module.

```bash
python -m competition.experiments.supervised_head.train \
  examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml \
  --per_device_train_batch_size=4 --train_on_completions_only=true --report_to=none
```

Use `competition.experiments.supervised_head.train_tiled` in the same command for checkpointed cross-entropy. To rerun the capacity comparison on one H100, set `BASE_TREE` to a clean checkout of the manifest's base commit and choose a new scratch directory.

```bash
python -m competition.experiments.supervised_head.capacity --base-tree "$BASE_TREE" \
  --root /tmp/halo-long-context --steps 10 --repeats 2
```

For the eight-step boundary trials, use `--steps 8 --repeats 1` and set `REF_SIGNALS=entropy,mean_token_accuracy` in the environment. In separate scratch directories, use `--points 16384x4 --variants base tiled` and `--points 16384x5 32768x3 --variants base compact tiled`.

Verify the model estimates and the per-step H100 output shapes against the saved measurements.

```bash
lean --run competition/experiments/supervised_head/Performance.lean
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

The tokenwise loss kernel comes from Dao-AILab’s FlashAttention package in the Halo image. [Upstream kernel](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post1/flash_attn/ops/triton/cross_entropy.py)

## Limits

The FlashAttention path supports single-GPU BF16 Qwen3 next-token training with finite logits. When an ignored logit is already NaN, its gradient can differ from Liger's. The full-length sweep with three repeats per side remains pending.

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pzheng460, 2026-12-02
