"""Checkpoint token tiles of Qwen's native causal loss while exposing the original logits to the trainer."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.loss.loss_utils import ForCausalLMLoss


@contextmanager
def tiled_causal_loss(causal, chunk_rows=1024):
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    native = causal.loss_function
    if native is not ForCausalLMLoss:
        raise ValueError("This experiment requires Qwen3's ordinary HF causal loss")

    def loss(
        logits,
        labels,
        vocab_size,
        num_items_in_batch=None,
        ignore_index=-100,
        shift_labels=None,
        **kwargs,
    ):
        if logits.numel() <= chunk_rows * vocab_size:
            return native(
                logits,
                labels,
                vocab_size,
                num_items_in_batch,
                ignore_index,
                shift_labels,
                **kwargs,
            )
        if shift_labels is None:
            shift_labels = F.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous()
        targets = shift_labels.reshape(-1).to(logits.device)
        normalizer = num_items_in_batch
        if normalizer is None:
            normalizer = (targets != ignore_index).sum()
            # Preserve the installed backend's exact mean-of-empty semantics.
            if normalizer.item() == 0:
                return native(
                    logits,
                    labels,
                    vocab_size,
                    None,
                    ignore_index,
                    shift_labels,
                    **kwargs,
                )
        elif torch.is_tensor(normalizer):
            normalizer = normalizer.to(logits.device)

        def chunk_sum(values, ids):
            # Native CE upcasts only this tile. A denominator of one selects sum reduction.
            return native(values, None, vocab_size, 1, ignore_index, ids, **kwargs)

        rows = logits.reshape(-1, vocab_size)
        terms = [
            checkpoint(chunk_sum, values, ids, use_reentrant=False, preserve_rng_state=False)
            for values, ids in zip(rows.split(chunk_rows), targets.split(chunk_rows), strict=True)
        ]
        return torch.stack(terms).sum() / normalizer

    was_set = "_loss_function" in causal.__dict__
    causal.loss_function = loss
    try:
        yield
    finally:
        if was_set:
            causal.loss_function = native
        else:
            del causal._loss_function
