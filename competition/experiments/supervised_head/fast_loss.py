"""Use the tokenwise CE shipped in Dao-AILab/flash-attention v2.8.3.post1.

The pinned flash_attn/ops/triton/cross_entropy.py reads BF16 logits, accumulates
logsumexp and probabilities in FP32 and can write gradients to a separate BF16
plane. Halo's original logits stay available for the accuracy and entropy metrics.
Parity is defined for finite training logits. A NaN in an ignored row can reach
FlashAttention's backward probabilities, whereas Liger skips that row entirely.
"""

from contextlib import contextmanager
from functools import partial

import torch
from torch.nn import functional as F
from transformers.loss.loss_utils import ForCausalLMLoss


class _MaskLigerIgnoredRows(torch.autograd.Function):
    """Skip ignored losses even if nonfinite, and reproduce Liger's zero times the upstream gradient."""

    @staticmethod
    def forward(ctx, losses, remapped):
        ctx.save_for_backward(remapped)
        return losses.masked_fill(remapped, 0)

    @staticmethod
    def backward(ctx, grad):
        (remapped,) = ctx.saved_tensors
        return grad * ~remapped, None


def fast_causal_loss(
    logits,
    labels,
    vocab_size,
    num_items_in_batch=None,
    ignore_index=-100,
    shift_labels=None,
    *,
    token_loss,
    empty_mean,
    nan_ignored_grad_at_zero=False,
    **kwargs,
):
    if logits.dtype != torch.bfloat16 or logits.shape[-1] != vocab_size or ignore_index != -100:
        raise ValueError("Fast Qwen3 CE expects BF16 logits over the model vocabulary and ignore_index=-100")
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    if shift_labels.shape != logits.shape[:-1] or shift_labels.dtype != torch.long:
        raise ValueError("Fast Qwen3 CE expects one int64 target per projected row")
    targets = shift_labels.reshape(-1).to(logits.device).contiguous()
    valid = targets != ignore_index
    # Flash CE silently treats an out-of-vocabulary target as absent. Preserve
    # the native error without synchronizing the host for valid training data.
    torch._assert_async((~valid | ((targets >= 0) & (targets < vocab_size))).all(), "Target outside the vocabulary")
    remapped = None
    if isinstance(num_items_in_batch, torch.Tensor):
        num_items_in_batch = num_items_in_batch.to(logits.device)
    if isinstance(num_items_in_batch, torch.Tensor) or num_items_in_batch == 0:
        if nan_ignored_grad_at_zero:
            # Native Liger scales its saved zero gradients by 1/0. Flash would
            # bypass these rows in backward. Remap just this exceptional case;
            # the device scalar stays on GPU and no vocabulary plane is copied.
            remapped = ~valid & (num_items_in_batch == 0)
            targets = targets.masked_fill(remapped, 0)
        else:
            # A zero global count with local targets is inconsistent. Torch and
            # Flash produce different nonfinite target gradients in this case.
            torch._assert_async(
                (num_items_in_batch != 0) | (~valid).all(), "Zero global count with supervised targets"
            )
    flat = logits.reshape(-1, vocab_size).contiguous()
    losses, _ = token_loss(flat, targets, ignore_index=ignore_index, inplace_backward=False)
    if remapped is not None:
        losses = _MaskLigerIgnoredRows.apply(losses, remapped)
    total = losses.sum()
    if num_items_in_batch is not None:
        return total / num_items_in_batch
    count = valid.sum()
    return torch.where(count != 0, total / count.clamp_min(1), empty_mean)


def prepare_fast_loss(causal, device):
    """Import and warm both Triton kernels before training. Only the grid uses the row count."""
    from flash_attn.ops.triton.cross_entropy import cross_entropy_loss  # noqa: PLC0415

    if causal.loss_function is not ForCausalLMLoss or causal.config.model_type != "qwen3":
        raise ValueError("Fast CE requires the native Qwen3 causal language-model loss")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Fast CE requires a CUDA device")
    vocab = causal.config.vocab_size
    with torch.no_grad():
        # The active CUDA backend defines the mean of a fully ignored batch.
        labels = torch.full((1, 1), -100, device=device, dtype=torch.long)
        dummy = torch.zeros((1, 1, vocab), device=device, dtype=torch.bfloat16)
        empty_mean = causal.loss_function(dummy, labels, vocab).detach()
    with torch.enable_grad():
        dummy.requires_grad_(True)
        zero_loss = causal.loss_function(dummy, labels, vocab, num_items_in_batch=0)
        (zero_grad,) = torch.autograd.grad(zero_loss, dummy)
        compute = partial(
            fast_causal_loss,
            token_loss=cross_entropy_loss,
            empty_mean=empty_mean,
            nan_ignored_grad_at_zero=bool(zero_grad[0, 0, 0].isnan().item()),
        )
        device_count = torch.ones((), device=device, dtype=torch.long)
        for rows in (1, 2):
            logits = torch.zeros((1, rows, vocab), device=device, dtype=torch.bfloat16, requires_grad=True)
            targets = torch.zeros((1, rows), device=device, dtype=torch.long)
            # Scalar sum broadcasts dloss; Liger's device-count mask also uses
            # a contiguous dloss. Warm both strides before the timer starts.
            for denominator in (1, device_count):
                loss = compute(logits, None, vocab, denominator, shift_labels=targets)
                torch.autograd.grad(loss, logits)
    torch.cuda.synchronize(device)
    return compute


@contextmanager
def use_fast_loss(causal, replacement):
    previous = causal.loss_function
    had_override = "_loss_function" in causal.__dict__
    causal.loss_function = replacement
    try:
        yield
    finally:
        if had_override:
            causal.loss_function = previous
        else:
            del causal._loss_function
