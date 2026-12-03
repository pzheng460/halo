"""Train single-GPU Qwen3 using supervised output positions and checkpointed cross-entropy tiles."""

from competition.experiments.supervised_head.trainers import TiledLossTrainer
from halo.entrypoints.script import with_distributed_teardown
from scripts.training import sft

if __name__ == "__main__":
    with_distributed_teardown(sft.main)(trainer_cls=TiledLossTrainer)
