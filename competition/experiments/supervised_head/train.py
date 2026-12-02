"""Train with the supervised-position output head using a single-GPU Qwen3 SFT recipe."""

from competition.experiments.supervised_head.projection import batch_projection_inputs
from halo.entrypoints.script import with_distributed_teardown
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.trainers.sft import DistributedSFTTrainer
from scripts.training import sft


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


if __name__ == "__main__":
    with_distributed_teardown(sft.main)(trainer_cls=SupervisedHeadTrainer)
