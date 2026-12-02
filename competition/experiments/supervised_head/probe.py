"""Diagnostic for the fixed single-GPU Qwen3 LoRA row. Run through run_probe.py."""

import functools
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "scripts/benchmarks/reference"))


def select_projection_inputs(inputs):
    """Retain every supervised prediction and a final ignored position for HF's internal shift."""
    labels = inputs["labels"]
    if labels.shape[0] != 1:
        raise ValueError("This experiment tests batch 1")
    targets = labels[0, 1:]
    positions = (targets != -100).nonzero(as_tuple=True)[0]
    if not positions.numel():
        return inputs
    final_position = labels.new_tensor([labels.shape[1] - 1])
    return {
        **inputs,
        "logits_to_keep": torch.cat([positions, final_position]),
        "labels": torch.cat([labels.new_full((1, 1), -100), targets[positions].unsqueeze(0)], dim=1),
    }


def install_probe(variant, instrument, folder):
    # Keep the tensor-only alignment check independent of Halo's training entry point.
    from halo.trainers import sft  # noqa: PLC0415
    from halo.trainers.distributed_trainer import DistributedTrainerMixin  # noqa: PLC0415

    trainer_class = sft.DistributedSFTTrainer
    original_compute = trainer_class.compute_loss
    original_step = DistributedTrainerMixin.training_step
    original_metrics = sft._record_loss_metrics
    state = {"step": 0, "active": False}
    profiles = []
    logged_metrics = []

    def timed(name, func):
        @functools.wraps(func)
        def inner(*args, **kwargs):
            if not state["active"]:
                return func(*args, **kwargs)
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            value = func(*args, **kwargs)
            end.record()
            state["events"][name] = (begin, end)
            if name == "projection":
                state["current"]["logit_shape"] = list(value.shape)
                state["current"]["logit_dtype"] = str(value.dtype)
                state["current"]["logit_bytes"] = value.numel() * value.element_size()
            return value

        return inner

    @functools.wraps(original_compute)
    def compute(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if variant == "compact":
            if (
                not model.training
                or return_outputs
                or self.label_smoother is not None
                or self.compute_loss_func is not None
            ):
                raise ValueError("Expected the reference row's ordinary, loss-only training path")
            inputs = select_projection_inputs(inputs)
        return original_compute(self, model, inputs, return_outputs, num_items_in_batch)

    def step(self, model, inputs, num_items_in_batch=None):
        state["step"] += 1
        step_id = state["step"]
        causal = None
        if instrument and step_id == 1:
            causal = next(m for m in model.modules() if type(m).__name__ == "Qwen3ForCausalLM")
            causal.lm_head.forward = timed("projection", causal.lm_head.forward)
            causal.loss_function = timed("loss", causal.loss_function)
            state["forward"] = f"{type(causal).__module__}.{type(causal).__name__}"
            state["liger"] = getattr(causal.config, "_halo_liger_applied_config", {})
        state["active"] = instrument and 2 <= step_id <= 4
        if state["active"]:
            labels = inputs["labels"][:, 1:]
            state["events"] = {}
            state["current"] = {
                "step": step_id,
                "supervised": int((labels != -100).sum()),
                "target_slots": labels.numel(),
            }
        result = original_step(self, model, inputs, num_items_in_batch)
        if state["active"]:
            torch.cuda.synchronize()
            row = state["current"]
            if set(state["events"]) != {"projection", "loss", "metrics"}:
                raise RuntimeError(f"Could not observe the requested runtime path: {list(state['events'])}")
            row["forward_ms"] = {key: start.elapsed_time(end) for key, (start, end) in state["events"].items()}
            profiles.append(row)
        if instrument and step_id == 1:
            # Sample each trainable adapter matrix after backward, before the optimizer update.
            samples = {}
            for name, param in model.named_parameters():
                if not param.requires_grad or param.grad is None:
                    continue
                grad = param.grad.detach().reshape(-1)
                stride = max(1, grad.numel() // 256)
                samples[name] = grad[::stride][:256].float().cpu()
            if not samples:
                raise RuntimeError("No adapter gradients were observed")
            torch.save(samples, folder / "grads.pt")
        state["active"] = False
        return result

    original_log = trainer_class.log

    def log(self, logs, *args, **kwargs):
        out = original_log(self, logs, *args, **kwargs)
        entry = self.state.log_history[-1] if self.state.log_history else {}
        if "loss" in entry:
            logged_metrics.append(
                {k: float(entry[k]) for k in ("loss", "entropy", "mean_token_accuracy") if k in entry}
            )
        return out

    trainer_class.log = log
    trainer_class.compute_loss = compute
    if instrument:
        sft._record_loss_metrics = timed("metrics", original_metrics)
        DistributedTrainerMixin.training_step = step

    def save():
        (folder / "probe.json").write_text(
            json.dumps(
                {
                    "profiles": profiles,
                    "forward": state.get("forward"),
                    "liger": state.get("liger"),
                    "logged_metrics": logged_metrics,
                }
            )
        )

    return save


if __name__ == "__main__":
    import recording

    folder = Path(os.environ["REF_OUT"]).parent
    save = install_probe(os.environ["PROBE_VARIANT"], os.environ["PROBE_INSTRUMENT"] == "1", folder)
    recording.main()
    save()
