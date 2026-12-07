"""FSDP 分片检查点。全体 rank 一起保存和加载模型与优化器；调度器与进度由 rank 0 写单文件，协调在 train_llm.py。"""

import json
import logging
from pathlib import Path

import torch
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.checkpoint import load, save

LOGGER = logging.getLogger(__name__)


def resolve_experiment_dir(args) -> tuple[bool, Path]:
    """
    「实验」= 给这次 run 起名，用来存 checkpoint / 断点续训。
    不传 --experiment-name：只训练、不落盘；传了：目录为 save_dir/实验名/
    """
    is_experiment = False
    exp_dir = Path(args.save_dir)
    if args.experiment_name is not None:
        is_experiment = True
        exp_dir = exp_dir / args.experiment_name
    return is_experiment, exp_dir


def ensure_experiment_dir(exp_dir: Path) -> None:
    LOGGER.info("Creating experiment root directory")
    # 多进程时由 train_llm 保证只让 rank 0 调用，并在前后 barrier
    exp_dir.mkdir(parents=True, exist_ok=True)


def resume_if_available(exp_dir, device, model, optimizer, lr_scheduler, state, ckpt_opts):
    """
    同名实验目录里已有 state.json → 续训。
    模型与优化器走分片检查点，每个 rank 只把自己的分片载入。
    返回 (state, resumed)。
    """
    resumed = False
    if not (exp_dir / "state.json").exists():
        return state, resumed

    # 先按当前分片方式造出空的 state_dict，load 再把磁盘上的分片填进来
    sharded_model_state, sharded_optimizer_state = get_state_dict(
        model, optimizer, options=ckpt_opts
    )
    load(
        dict(model=sharded_model_state, optimizer=sharded_optimizer_state),
        checkpoint_id=exp_dir / "checkpoint",
    )
    set_state_dict(
        model,
        optimizer,
        model_state_dict=sharded_model_state,
        optim_state_dict=sharded_optimizer_state,
        options=ckpt_opts,
    )
    # 调度器 state_dict 含步数等非张量，不能用 weights_only
    lr_scheduler.load_state_dict(
        torch.load(exp_dir / "lr_scheduler.pt", map_location=device, weights_only=False)
    )
    with open(exp_dir / "state.json") as fp:
        state = json.load(fp)
    state.pop("running_loss", None)
    resumed = True
    return state, resumed


def save_sharded_checkpoint(exp_dir, model, optimizer, lr_scheduler, state, ckpt_opts, *, rank: int):
    """
    全体 rank 都要调用：get_state_dict / save 是集合通信。
    学习率调度器和训练进度是单份文件，只由 rank 0 写。
    """
    sharded_model_state, sharded_optimizer_state = get_state_dict(
        model, optimizer, options=ckpt_opts
    )
    save(
        dict(model=sharded_model_state, optimizer=sharded_optimizer_state),
        checkpoint_id=exp_dir / "checkpoint",
    )
    if rank == 0:
        torch.save(lr_scheduler.state_dict(), exp_dir / "lr_scheduler.pt")
        with open(exp_dir / "state.json", "w") as fp:
            json.dump(state, fp)
