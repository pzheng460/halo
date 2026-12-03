"""Train with the supervised-position output head using a single-GPU Qwen3 SFT recipe."""

from competition.experiments.supervised_head.trainers import SupervisedHeadTrainer
from halo.entrypoints.script import with_distributed_teardown
from scripts.training import sft

if __name__ == "__main__":
    with_distributed_teardown(sft.main)(trainer_cls=SupervisedHeadTrainer)
