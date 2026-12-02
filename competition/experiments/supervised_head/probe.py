"""Diagnostic for the fixed single-GPU Qwen3 LoRA row. Run through run_probe.py."""

import functools
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd() / "scripts/benchmarks/reference"))


def install_probe(instrument, folder):
    from halo.trainers import sft  # noqa: PLC0415
    from halo.trainers.distributed_trainer import DistributedTrainerMixin  # noqa: PLC0415

    trainer_class = sft.DistributedSFTTrainer
    original_step = DistributedTrainerMixin.training_step
    original_metrics = sft._record_loss_metrics
    state = {"step": 0, "active": False}
    profiles = []
    projection_outputs = []
    logged_metrics = []

    def record_projection(_module, _args, logits):
        # Tensor metadata only: retaining the tensor here would change peak GPU memory.
        projection_outputs.append(
            {
                "step": state["step"],
                "shape": list(logits.shape),
                "dtype": str(logits.dtype),
                "bytes": logits.numel() * logits.element_size(),
            }
        )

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

    def step(self, model, inputs, num_items_in_batch=None):
        state["step"] += 1
        step_id = state["step"]
        causal = None
        if instrument and step_id == 1:
            causal = next(m for m in model.modules() if type(m).__name__ == "Qwen3ForCausalLM")
            causal.lm_head.forward = timed("projection", causal.lm_head.forward)
            causal.lm_head.register_forward_hook(record_projection)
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
    if instrument:
        sft._record_loss_metrics = timed("metrics", original_metrics)
        DistributedTrainerMixin.training_step = step

    def save():
        (folder / "probe.json").write_text(
            json.dumps(
                {
                    "profiles": profiles,
                    "projection_outputs": projection_outputs,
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
    save = install_probe(os.environ["PROBE_INSTRUMENT"] == "1", folder)
    recording.main()
    save()
