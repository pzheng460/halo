"""Select supervised predictions after the full Qwen3 backbone."""

from contextlib import contextmanager

import torch


def _supervised_rows(inputs):
    labels = inputs["labels"]
    if labels.ndim != 2 or labels.shape != inputs["input_ids"].shape or labels.shape[0] == 0:
        raise ValueError("Supervised output projection requires aligned [batch, sequence] token IDs and labels")
    mask = labels != -100
    mask[:, :1] = False  # No position predicts the first token of its own sequence.
    targets = mask.flatten().nonzero(as_tuple=True)[0]
    if not targets.numel() or targets.numel() == labels[:, 1:].numel():
        return None, None
    # HF shifts labels one place left and ignores the final logit. Keep one sentinel
    # across the packed predictions; the leading ignored label is removed by the shift.
    positions = torch.cat([targets - 1, targets.new_tensor([labels.numel() - 1])])
    selected_labels = labels.reshape(-1).index_select(0, targets)
    packed_labels = torch.cat([labels.new_full((1,), -100), selected_labels]).unsqueeze(0)
    return positions, packed_labels


def select_projection_inputs(inputs):
    """Use Qwen's sequence-axis selector directly for one sequence."""
    if inputs["labels"].ndim != 2 or inputs["labels"].shape[0] != 1:
        raise ValueError("The single-sequence selection path requires [1, sequence] labels")
    positions, packed_labels = _supervised_rows(inputs)
    if positions is None:
        return inputs
    return {**inputs, "logits_to_keep": positions, "labels": packed_labels}


@contextmanager
def batch_projection_inputs(model, inputs):
    """Pack unequal target counts across examples at the vocabulary projection boundary."""
    labels = inputs["labels"]
    if labels.ndim == 2 and labels.shape[0] == 1:
        yield select_projection_inputs(inputs)
        return
    positions, packed_labels = _supervised_rows(inputs)
    if positions is None:
        yield inputs
        return

    def gather_hidden(_module, args):
        (hidden,) = args
        if hidden.shape[:2] != labels.shape:
            raise ValueError("The vocabulary head must receive the full batched Qwen3 hidden states")
        packed = hidden.flatten(0, 1).index_select(0, positions)
        return (packed.unsqueeze(0),)

    # Only the output head sees the packed layout. Positional encoding, attention,
    # PEFT, and the trainer's count of attended input tokens keep the original batch.
    with model.get_output_embeddings().register_forward_pre_hook(gather_hidden):
        yield {**inputs, "labels": packed_labels}
