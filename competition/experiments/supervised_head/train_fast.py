"""Train Qwen3 with supervised-position projection and out-of-place FlashAttention CE."""

from competition.experiments.supervised_head.trainers import FastLossTrainer
from halo.entrypoints.script import with_distributed_teardown
from scripts.training import sft

if __name__ == "__main__":
    with_distributed_teardown(sft.main)(trainer_cls=FastLossTrainer)
