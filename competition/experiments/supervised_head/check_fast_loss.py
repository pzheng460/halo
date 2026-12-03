"""Compare fast CE with the native Qwen3 loss. Use --device cuda to exercise FlashAttention."""

import argparse
from functools import partial

import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from competition.experiments.supervised_head.fast_loss import fast_causal_loss, prepare_fast_loss, use_fast_loss


def cpu_token_loss(values, targets, *, ignore_index, inplace_backward):
    assert not inplace_backward
    losses = F.cross_entropy(values.float(), targets, ignore_index=ignore_index, reduction="none")
    return losses, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--liger", action="store_true", help="Enable Halo's competition CUDA cross-entropy backend")
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.liger:
        if device.type != "cuda":
            parser.error("--liger requires --device cuda")
        from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy  # noqa: PLC0415

        patch_loss_utils_cross_entropy()
    torch.set_num_threads(1)
    torch.manual_seed(19)
    vocab = 157
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=vocab,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
    ).to(device, torch.bfloat16)
    native = model.loss_function
    if device.type == "cuda":
        fast = prepare_fast_loss(model, device)
        if args.liger:
            assert fast.keywords["nan_ignored_grad_at_zero"]
    else:
        # Only the tokenwise operator is supplied by torch on CPU. Shifting,
        # reduction, validity checks and autograd all use the production wrapper.
        fast = partial(fast_causal_loss, token_loss=cpu_token_loss, empty_mean=torch.tensor(float("nan")))
    seed = torch.randn(3, 7, vocab, device=device, dtype=torch.bfloat16)
    labels = torch.randint(vocab, (3, 7), device=device)
    labels[:, 1::3] = -100
    labels[1, :] = -100
    explicit = torch.full((3, 14), -100, device=device, dtype=torch.long)
    explicit[:, ::2] = labels
    count = 0
    worst_loss = 0.0
    worst_gradient = 0.0
    for targets in (labels, torch.full_like(labels, -100)):
        for shift in (None, explicit[:, ::2]):
            denominators = [None, 11, torch.tensor(13, device=device)]
            has_targets = bool(((targets[..., 1:] if shift is None else shift) != -100).any())
            if args.liger or not has_targets:
                denominators.extend([0, torch.tensor(0, device=device)])
            for denom in denominators:
                results = []
                for fn in (native, fast):
                    logits = seed.detach().clone().requires_grad_(True)
                    # HF expects explicitly shifted labels in contiguous storage.
                    shifted = shift.contiguous() if shift is not None and fn is native else shift
                    loss = fn(logits, targets, vocab, num_items_in_batch=denom, shift_labels=shifted)
                    (0.75 * loss).backward()
                    assert torch.equal(logits, seed)
                    results.append((loss.detach(), logits.grad.float()))
                (base_loss, base_grad), (head_loss, head_grad) = results
                torch.testing.assert_close(base_loss, head_loss, rtol=2e-6, atol=2e-6, equal_nan=True)
                torch.testing.assert_close(base_grad, head_grad, rtol=0.008, atol=1e-6, equal_nan=True)
                if args.liger and denom is not None and denom == 0 and not has_targets:
                    assert base_loss.isnan() and base_grad.isnan().all()
                if base_loss.isfinite():
                    worst_loss = max(worst_loss, float((base_loss - head_loss).abs()))
                finite = base_grad.isfinite() & head_grad.isfinite()
                if finite.any():
                    worst_gradient = max(worst_gradient, float((base_grad[finite] - head_grad[finite]).abs().max()))
                count += 1
    # Keep these checks on CPU. A device-side assertion would poison the CUDA context.
    if device.type == "cpu":
        for bad_count in (0, torch.tensor(0)):
            try:
                fast(seed, labels, vocab, num_items_in_batch=bad_count)
            except RuntimeError as e:
                assert "Zero global count with supervised targets" in str(e)
            else:
                raise AssertionError("inconsistent global count passed validation")
        for invalid in (-2, vocab):
            bad = labels.clone()
            bad[0, 1] = invalid
            try:
                fast(seed, bad, vocab)
            except RuntimeError as e:
                assert "outside the vocabulary" in str(e)
            else:
                raise AssertionError("invalid target passed validation")
    ids = torch.randint(vocab, (2, 9), device=device)
    outputs = model(ids, labels=ids, use_cache=False)
    with use_fast_loss(model, fast):
        candidate = model(ids, labels=ids, use_cache=False)
    assert model.loss_function is native
    torch.testing.assert_close(candidate.loss, outputs.loss, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(candidate.logits, outputs.logits, rtol=0, atol=0)
    print(  # noqa: T201 -- report test scope and numeric differences.
        f"{device} (Liger={args.liger}) checked {count} direct comparisons and a Qwen3 forward; "
        f"max loss delta {worst_loss:g}, max logit-gradient delta {worst_gradient:g}"
    )


if __name__ == "__main__":
    main()
