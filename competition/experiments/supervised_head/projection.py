"""Select next-token predictions for the single-sequence Qwen3 output head."""

import torch


def select_projection_inputs(inputs):
    """Retain every supervised prediction and a final ignored position for HF's internal shift."""
    labels = inputs["labels"]
    if labels.ndim != 2 or labels.shape[0] != 1 or labels.shape != inputs["input_ids"].shape:
        raise ValueError("Supervised output projection requires one aligned sequence of token IDs and labels")
    targets = labels[0, 1:]
    positions = (targets != -100).nonzero(as_tuple=True)[0]
    if not positions.numel() or positions.numel() == targets.numel():
        return inputs
    final_position = labels.new_tensor([labels.shape[1] - 1])
    return {
        **inputs,
        "logits_to_keep": torch.cat([positions, final_position]),
        "labels": torch.cat([labels.new_full((1, 1), -100), targets[positions].unsqueeze(0)], dim=1),
    }
