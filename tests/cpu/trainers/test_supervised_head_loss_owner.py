"""The compact Qwen3 training path resolves its loss owner only when the model changes."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from competition.experiments.supervised_head import trainers


@pytest.mark.cpu
def test_fast_loss_owner_follows_replacement_and_skips_repeated_unwrap(monkeypatch):
    config = Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    first, second = Qwen3ForCausalLM(config), Qwen3ForCausalLM(config)
    wrapped = torch.nn.DataParallel(first)
    native = first.loss_function
    replacements = {first: Mock(), second: Mock()}
    unwrap = Mock(wraps=trainers.base_transformers_model)
    prepare = Mock(side_effect=lambda owner, device: replacements[owner])
    monkeypatch.setattr(trainers, "base_transformers_model", unwrap)
    monkeypatch.setattr(trainers, "prepare_fast_loss", prepare)

    def init(self):
        self.model = first
        self.accelerator = SimpleNamespace(device=torch.device("cpu"))

    def active_loss(self, model, inputs, return_outputs, num_items_in_batch):
        owner = model.module if model is wrapped else model
        return owner.loss_function

    monkeypatch.setattr(trainers.SupervisedHeadTrainer, "__init__", init)
    monkeypatch.setattr(trainers.SupervisedHeadTrainer, "compute_loss", active_loss)
    trainer = trainers.FastLossTrainer()
    for model in (first, first, wrapped, wrapped, second, second):
        owner = first if model is wrapped else model
        assert trainer.compute_loss(model, {}) is replacements[owner]
        assert owner.loss_function is native
    assert [call.args[0] for call in unwrap.call_args_list] == [first, wrapped, second]
    assert [call.args[0] for call in prepare.call_args_list] == [first, second]
    assert trainer.compute_loss(second, {}, return_outputs=True) is native
    assert trainer.compute_loss(second.eval(), {}) is native


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
