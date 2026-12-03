"""Single-GPU Qwen3 trainers that project and score supervised predictions."""

from weakref import ref

from competition.experiments.supervised_head.fast_loss import prepare_fast_loss, use_fast_loss
from competition.experiments.supervised_head.projection import batch_projection_inputs
from competition.experiments.supervised_head.tiled_loss import tiled_causal_loss
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.sft import DistributedSFTTrainer


class SupervisedHeadTrainer(DistributedSFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training and not return_outputs:
            if (
                self.model.config.model_type != "qwen3"
                or self.args.world_size != 1
                or self.label_smoother is not None
                or self.compute_loss_func is not None
                or self.args.loss_type != "nll"
                or "logits_to_keep" in inputs
                or "shift_labels" in inputs
                or TREE_ATTENTION_KEY in inputs
                or getattr(getattr(self.model, "active_peft_config", None), "is_prompt_learning", False)
            ):
                raise ValueError("Supervised output projection requires ordinary single-GPU Qwen3 next-token training")
            with batch_projection_inputs(model, inputs) as compact_inputs:
                return super().compute_loss(model, compact_inputs, return_outputs, num_items_in_batch)
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


class TiledLossTrainer(SupervisedHeadTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training and not return_outputs:
            with tiled_causal_loss(base_transformers_model(model)):
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


class FastLossTrainer(SupervisedHeadTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._bind_fast_loss(self.model)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training and not return_outputs:
            if self._loss_model() is not model:
                self._bind_fast_loss(model)
            with use_fast_loss(self._loss_owner(), self._fast_loss):
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)

    def _bind_fast_loss(self, model):
        # Unwrapping a PEFT model recursively visits every adapter twice. Resolve
        # it when the caller changes models, outside the repeated minibatch path.
        causal = base_transformers_model(model)
        previous = getattr(self, "_loss_owner", None)
        if previous is None or previous() is not causal:
            self._fast_loss = prepare_fast_loss(causal, self.accelerator.device)
            self._loss_owner = ref(causal)
        self._loss_model = ref(model)
