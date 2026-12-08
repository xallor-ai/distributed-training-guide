"""FSDP 分片检查点：全体 rank 保存分片，rank 0 发布完整训练进度。"""

import json

import torch
from torch import distributed as dist
from torch.distributed.checkpoint import load, save
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)

CKPT_OPTIONS = StateDictOptions(full_state_dict=False, cpu_offload=True)


def save_checkpoint(exp_dir, model, optimizer, lr_scheduler, state, device):
    # 每个更新步使用独立目录，写完后才发布 state.json。
    checkpoint_dir = exp_dir / f"step-{state['global_step']:08d}"
    model_state, optimizer_state = get_state_dict(model, optimizer, options=CKPT_OPTIONS)
    save(
        {"model": model_state, "optimizer": optimizer_state},
        checkpoint_id=checkpoint_dir / "shards",
    )
    # 每个 rank 的随机数状态可能不同；汇总后由 rank 0 一次写入。
    rng_state = {"cpu": torch.get_rng_state()}
    if device.type != "cpu":
        rng_state["device"] = torch.get_device_module(device).get_rng_state(device)
    rng_states = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(rng_state, rng_states, dst=0)
    if dist.get_rank() == 0:
        torch.save(
            {"lr_scheduler": lr_scheduler.state_dict(), "rng_states": rng_states},
            checkpoint_dir / "training.pt",
        )
        # 发布标记最后替换，恢复时只选择已经保存完的检查点。
        pending = exp_dir / "state.json.tmp"
        pending.write_text(json.dumps(state), encoding="utf-8")
        pending.replace(exp_dir / "state.json")
    dist.barrier()


def resume_if_available(exp_dir, device, model, optimizer, lr_scheduler, state):
    marker = exp_dir / "state.json"
    if not marker.exists():
        return state, False
    state = json.loads(marker.read_text(encoding="utf-8"))
    checkpoint_dir = exp_dir / f"step-{state['global_step']:08d}"
    training = torch.load(checkpoint_dir / "training.pt", map_location="cpu", weights_only=True)
    if len(training["rng_states"]) != dist.get_world_size():
        raise ValueError("本章按原 world_size 恢复各 rank 的进度和随机数状态")
    model_state, optimizer_state = get_state_dict(model, optimizer, options=CKPT_OPTIONS)
    load(
        {"model": model_state, "optimizer": optimizer_state},
        checkpoint_id=checkpoint_dir / "shards",
    )
    set_state_dict(
        model,
        optimizer,
        model_state_dict=model_state,
        optim_state_dict=optimizer_state,
        options=CKPT_OPTIONS,
    )
    lr_scheduler.load_state_dict(training["lr_scheduler"])
    rng_state = training["rng_states"][dist.get_rank()]
    torch.set_rng_state(rng_state["cpu"])
    if device.type != "cpu":
        torch.get_device_module(device).set_rng_state(rng_state["device"], device)
    return state, True
