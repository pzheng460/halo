"""Train single-GPU Qwen3 using supervised output positions and checkpointed cross-entropy tiles."""

from competition.experiments.supervised_head.tiled_loss import tiled_causal_loss
from competition.experiments.supervised_head.train import SupervisedHeadTrainer
from halo.entrypoints.script import with_distributed_teardown
from halo.models.introspection.unwrapping import base_transformers_model
from scripts.training import sft


class TiledLossTrainer(SupervisedHeadTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if model.training and not return_outputs:
            with tiled_causal_loss(base_transformers_model(model)):
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


if __name__ == "__main__":
    with_distributed_teardown(sft.main)(trainer_cls=TiledLossTrainer)
