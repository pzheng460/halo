"""Check the token shift and all model gradients on a small deterministic fp32 Qwen3 model."""

import json

import torch
from projection import select_projection_inputs
from transformers import Qwen3Config, Qwen3ForCausalLM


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
    tokens = torch.randint(0, 157, (1, 19))
    rows = {
        "all": list(range(19)),
        "isolated_and_spans": [0, 2, 4, 5, 6, 12, 17],
        "first_prediction": [1],
        "last_prediction": [18],
        "no_next_token": [0],
    }
    results = {}
    for key, positions in rows.items():
        labels = torch.full_like(tokens, -100)
        labels[:, positions] = tokens[:, positions]
        inputs = {"input_ids": tokens, "labels": labels, "attention_mask": torch.ones_like(tokens), "use_cache": False}
        compact = select_projection_inputs(inputs)
        gradients = []
        losses = []
        for batch in (inputs, compact):
            model.zero_grad(set_to_none=True)
            loss = model(**batch, num_items_in_batch=max(1, int((labels[:, 1:] != -100).sum()))).loss
            loss.backward()
            losses.append(loss.detach())
            gradients.append(torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.grad is not None]))
        torch.testing.assert_close(losses[0], losses[1], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gradients[0], gradients[1], rtol=2e-5, atol=2e-6)
        results[key] = {
            "loss_abs_delta": abs(float(losses[0] - losses[1])),
            "all_gradients_max_abs_delta": float((gradients[0] - gradients[1]).abs().max()),
        }
    print(json.dumps(results, indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
