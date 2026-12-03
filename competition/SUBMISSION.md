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

At 16384 × 4 on one H100, each variant trained for 12 steps in three launches on identical batches. Throughput is the median from steps 6–12. All loss, batch, order, entropy and accuracy checks passed. [Recorded training steps and comparisons](experiments/supervised_head/flash_ce.json)

| Trainer | Tokens/s/GPU | Peak allocated GiB |
| --- | ---: | ---: |
| Original Halo | 10224.82 | 75.82 |
| Checkpointed cross-entropy | 10115.76 | 50.57 |
| FlashAttention cross-entropy | 10363.71 | 50.28 |

Flash CE saved 25.54 GiB (33.69%). Its 1.3583% throughput gain over the original narrowly cleared the 1.3564% noise margin. Against the checkpointed variant the gain was 2.4511%, with a 1.4184% margin.

At 1024 × 1, the standard reference command completed 100 candidate steps at 1800.35 tokens/s and 9.02 GiB. An earlier baseline measured 1953.85 tokens/s and 9.35 GiB in a separate allocation. [Baseline measurements](opt_hf_baseline.json) · [Candidate measurement](experiments/supervised_head/flash_ce.json)

Earlier pilots compared the original and compact head on the same H100, with seed 42 and throughput measured from step 6.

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

At 16384 × 5 compact and tiled reached 10273 and 10083 tokens/s. At 32768 × 3 tiled completed eight steps at 7524 tokens/s. Flash CE later completed the same eight steps at 69.72 GiB and 7702 tokens/s, with matching rows and losses within tolerance. The two 32768 × 3 runs used separate H100 allocations.

The standalone trainer reproduced the predicted reduction at the output of the vocabulary projection on the same training batches. [Per-step H100 tensor shapes, dtypes and bytes](experiments/supervised_head/projection_window.json)

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
env HALO_QWEN3_FLASH_CE=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 1024x1
```

For the three-way pilot on one H100, set `BASE_TREE` to a clean checkout of the manifest's base commit. Use a fresh scratch directory.

```bash
REF_SIGNALS=entropy,mean_token_accuracy python -m competition.experiments.supervised_head.capacity \
  --base-tree "$BASE_TREE" --root /tmp/halo-flash-ce --points 16384x4 \
  --variants fast tiled base --steps 12 --repeats 3
```

The earlier capacity trials use the same driver. For the ten-step comparison omit `--points` and set `--variants base compact --steps 10 --repeats 2`. For the eight-step boundary trial use `--points 16384x5 32768x3 --variants base compact tiled --steps 8 --repeats 1`. To run the correctness checks in the Halo image:

```bash
python -m competition.experiments.supervised_head.check_fast_loss --device cuda --liger
lean --run competition/experiments/supervised_head/Performance.lean
```

## What it builds on

The tokenwise loss kernel comes from Dao-AILab’s FlashAttention package in the Halo image. [Upstream kernel](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3.post1/flash_attn/ops/triton/cross_entropy.py)

## Limits

The FlashAttention path supports single-GPU BF16 Qwen3 next-token training with finite logits. When an ignored logit is already NaN, its gradient can differ from Liger's. The full-length sweep with three repeats per side remains pending.

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @pzheng460, 2026-12-02
