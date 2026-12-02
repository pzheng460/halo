"""Compare shifted logits, metrics, losses and gradients on tiny fp32 Qwen3 and LoRA models."""

import json
from contextlib import nullcontext

import torch
from peft import LoraConfig, get_peft_model
from projection import batch_projection_inputs
from transformers import Qwen3Config, Qwen3ForCausalLM


def check_batch(model, inputs):
    labels = inputs["labels"]
    count = int((labels[:, 1:] != -100).sum())
    use_dense = count == 0 or count == labels[:, 1:].numel()
    losses = []
    gradients = []
    supervised = []
    for compact in (False, True):
        model.zero_grad(set_to_none=True)
        with batch_projection_inputs(model, inputs) if compact else nullcontext(inputs) as batch:
            assert batch["input_ids"] is inputs["input_ids"] and batch["attention_mask"] is inputs["attention_mask"]
            out = model(**batch, num_items_in_batch=max(1, count))
            expected = labels.shape if use_dense or not compact else (1, count + 1)
            assert tuple(out.logits.shape[:2]) == tuple(expected)
            shift_labels = batch["labels"][:, 1:]
            mask = shift_labels != -100
            logits = out.logits.detach()[:, :-1][mask]
            log_probs = logits.log_softmax(-1)
            supervised.append((shift_labels[mask], logits, logits.argmax(-1), -(log_probs.exp() * log_probs).sum()))
        # As in Trainer, backward runs after compute_loss has returned and removed the hook.
        out.loss.backward()
        losses.append(out.loss.detach())
        gradients.append(torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.grad is not None]))

    for dense, compact in zip(*supervised, strict=True):
        torch.testing.assert_close(dense, compact, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(losses[0], losses[1], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=2e-5, atol=2e-6)
    return {
        "loss_abs_delta": abs(float(losses[0] - losses[1])),
        "all_gradients_max_abs_delta": float((gradients[0] - gradients[1]).abs().max()),
    }


def main():
    torch.manual_seed(81)
    torch.set_num_threads(1)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=157,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            tie_word_embeddings=True,
            attention_dropout=0.0,
        )
    )
    tokens = torch.randint(0, 157, (3, 19))
    all_positions = list(range(19))
    rows = {
        "all": [all_positions],
        "isolated_and_spans": [[0, 2, 4, 5, 6, 12, 17]],
        "first_prediction": [[1]],
        "last_prediction": [[18]],
        "no_next_token": [[0]],
        "disjoint_masks": [[1, 3, 5], [4, 18], [0, 2, 17]],
        "ignored_middle_row": [[0, 1], [], [0, 18]],
        "dense_rows": [all_positions, all_positions],
        "all_ignored": [[], [0]],
        "unequal_padded": [[], [2, 3, 4, 5], [1, 5]],
    }
    results = {}
    for variant in ("plain", "lora"):
        if variant == "lora":
            model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=4, target_modules=["q_proj", "v_proj"]))
        for key, positions in rows.items():
            ids = tokens[: len(positions)]
            labels = torch.full_like(ids, -100)
            for row, indices in enumerate(positions):
                labels[row, indices] = ids[row, indices]
            attention = torch.ones_like(ids)
            if key == "unequal_padded":
                attention[0, :4] = 0
                attention[1, :1] = 0
                attention[2, 6:] = 0
            inputs = {"input_ids": ids, "labels": labels, "attention_mask": attention, "use_cache": False}
            results[f"{variant}/{key}"] = check_batch(model, inputs)
    print(json.dumps(results, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
