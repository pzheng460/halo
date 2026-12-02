"""Check packed input labels, model logits, TRL metrics and gradients against the native loss."""

import json
from contextlib import nullcontext

import torch
from peft import LoraConfig, get_peft_model
from projection import batch_projection_inputs
from tiled_loss import tiled_causal_loss
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl.trainer.utils import entropy_from_logits


def lane(model, ids, labels, attention, denominator, tiled):
    model.zero_grad(set_to_none=True)
    inputs = {
        "input_ids": ids,
        "labels": labels,
        "attention_mask": attention,
        "use_cache": False,
    }
    causal = model.get_base_model() if hasattr(model, "peft_config") else model
    with (
        batch_projection_inputs(model, inputs) as batch,
        tiled_causal_loss(causal, 3) if tiled else nullcontext(),
    ):
        output = model(**batch, num_items_in_batch=denominator)
        logits = output.logits.detach()
        targets = batch["labels"][:, 1:]
        keep = targets != -100
        shift_logits = logits[:, :-1]
        entropy = (entropy_from_logits(shift_logits) * keep).sum()
        accurate = ((shift_logits.argmax(-1) == targets) & keep).sum()
    output.loss.backward()
    grads = torch.cat([p.grad.detach().flatten().float() for p in model.parameters() if p.grad is not None])
    return logits, entropy, accurate, output.loss.detach(), grads


def saved_ce_elements(dtype, model):
    samples = {}
    for tiled in [False, True]:
        mask = torch.arange(38)[None, :] % 157
        logits = torch.zeros((1, 38, 157), dtype=dtype, requires_grad=True)
        held = []

        def pack(t, sizes=held):
            if t.dtype == torch.float32:
                sizes.append(t.numel())
            return t

        with (
            torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t),
            tiled_causal_loss(model, 3) if tiled else nullcontext(),
        ):
            loss = model.loss_function(logits, mask, 157, num_items_in_batch=37)
        loss.backward()
        samples["tiled" if tiled else "native"] = max(held, default=0)
    assert samples["native"] >= 157 * 37
    if dtype == torch.bfloat16:
        assert samples["tiled"] < 157
    return samples


def main():
    torch.set_num_threads(1)
    limits = {}
    cases = {
        "all_supervised": [list(range(15))] * 3,
        "disjoint_targets": [[0, 1, 4, 14], [2, 6, 9], [1, 5, 12, 14]],
        "padded_and_empty": [[], [2, 3, 4, 5], [1, 5]],
        "all_ignored": [[], [0], []],
    }
    max_loss = max_grad = 0.0
    n = 0
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(13)
        cfg = Qwen3Config(
            vocab_size=157,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attention_dropout=0,
        )
        model = Qwen3ForCausalLM(cfg).to(dtype)
        ids = torch.randint(0, 157, (3, 15))
        limits[str(dtype)] = saved_ce_elements(dtype, model)
        for adapter in (False, True):
            if adapter:
                model = get_peft_model(
                    model,
                    LoraConfig(task_type="CAUSAL_LM", r=4, target_modules=["q_proj", "v_proj"]),
                )
            for name, positions in cases.items():
                labels = torch.full_like(ids, -100)
                for i, valid in enumerate(positions):
                    labels[i, valid] = ids[i, valid]
                attention = torch.ones_like(ids)
                if name == "padded_and_empty":
                    attention[0, :3] = 0
                    attention[1, :1] = 0
                    attention[2, 8:] = 0
                for denom in (None, 7, torch.tensor(19)):
                    a, b = [lane(model, ids, labels, attention, denom, tiled) for tiled in (False, True)]
                    for index in range(3):
                        torch.testing.assert_close(a[index], b[index], rtol=0, atol=0)
                    torch.testing.assert_close(a[3], b[3], rtol=1e-6, atol=1e-6, equal_nan=True)
                    torch.testing.assert_close(a[4], b[4], rtol=0, atol=2e-6, equal_nan=True)
                    loss_delta = float((a[3] - b[3]).abs())
                    max_loss = max(max_loss, loss_delta)
                    max_grad = max(max_grad, float((a[4] - b[4]).abs().max()))
                    n += 1
    print(  # noqa: T201 -- the standalone check prints its numeric results.
        json.dumps(
            {
                "cases": n,
                "max_abs_loss_delta": max_loss,
                "max_abs_grad_delta": max_grad,
                "largest_fp32_tensor_saved_for_ce_by_autograd_elements": limits,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
