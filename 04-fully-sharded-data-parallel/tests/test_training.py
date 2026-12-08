"""离线测试：pytest -q tests/test_training.py。"""

import sys
from pathlib import Path

import pytest
import torch
from torch import distributed as dist
from transformers import LlamaConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_data import group_texts
from train_llm import initialize_module, _get_parser
from checkpoint import save_checkpoint, resume_if_available


@pytest.mark.parametrize("length,expected", [(3, []), (4, [[0, 1, 2, 3]]), (9, [[0, 1, 2, 3], [4, 5, 6, 7]])])
def test_packing_keeps_only_full_blocks(length, expected):
    result = group_texts({"input_ids": [list(range(length))]}, seq_length=4)
    assert result["input_ids"] == expected
    assert result["labels"] == expected


def test_device_selection():
    for device in ("cuda", "musa"):
        assert _get_parser().parse_args(["--artifact-dir", "unused", "--device", device]).device == device


def test_meta_materialization_and_training():
    config = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=32, tie_word_embeddings=False,
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.to_empty(device="cpu")
    model.apply(initialize_module)
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        assert not tensor.is_meta, name
        assert torch.isfinite(tensor).all(), name
        if "layernorm.weight" in name or name == "model.norm.weight":
            assert torch.equal(tensor, torch.ones_like(tensor)), name
    rope = model.model.rotary_emb
    expected, _ = rope.rope_init_fn(config, torch.device("cpu"))
    torch.testing.assert_close(rope.inv_freq, expected)
    tokens = torch.randint(0, 32, (2, 8))
    loss = model(input_ids=tokens, labels=tokens).loss
    assert torch.isfinite(loss)
    loss.backward()
    torch.optim.AdamW(model.parameters()).step()


def test_checkpoint_resumes_optimizer_scheduler_progress_and_rng(tmp_path):
    dist.init_process_group("gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1)
    try:
        def setup():
            model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.25))
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
            return model, optimizer, scheduler

        def step(model, optimizer, scheduler):
            loss = model(torch.randn(2, 4)).square().mean()
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            return loss.detach()

        torch.manual_seed(7)
        model, optimizer, scheduler = setup()
        step(model, optimizer, scheduler)
        state = {"epoch": 0, "epoch_step": 1, "global_step": 1}
        save_checkpoint(tmp_path, model, optimizer, scheduler, state, torch.device("cpu"))
        expected_loss = step(model, optimizer, scheduler)
        restored, restored_opt, restored_sched = setup()
        actual_state, resumed = resume_if_available(
            tmp_path, torch.device("cpu"), restored, restored_opt, restored_sched, {}
        )
        assert resumed and actual_state == state
        actual_loss = step(restored, restored_opt, restored_sched)
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        for actual, expected in zip(restored.parameters(), model.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert restored_sched.state_dict() == scheduler.state_dict()
    finally:
        dist.destroy_process_group()
