import argparse
import logging
import multiprocessing
import os

import torch
from torch import distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
from torch.distributed.checkpoint.state_dict import StateDictOptions
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, default_data_collator
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding

from checkpoint import (
    ensure_experiment_dir,
    resolve_experiment_dir,
    resume_if_available,
    save_sharded_checkpoint,
)
from data import load_and_preprocess_data

LOGGER = logging.getLogger(__name__)


def reset_rope(self: LlamaRotaryEmbedding):
    # inv_freq 是 buffer。to_empty 会清掉它，reset_parameters 默认不会重建，这里补上
    self.inv_freq, self.attention_scaling = self.rope_init_fn(
        self.config, self.inv_freq.device
    )
    self.original_inv_freq = self.inv_freq


# LlamaRMSNorm 同样只有 weight buffer，ones_ 把它填回 1
LlamaRMSNorm.reset_parameters = lambda self: torch.nn.init.ones_(self.weight)
LlamaRotaryEmbedding.reset_parameters = reset_rope


@record
def main():
    parser = _get_parser()
    args = parser.parse_args()

    # torchrun 注入的环境变量（每个进程各自一份）
    rank = int(os.environ["RANK"])  # 全局进程编号
    local_rank = int(os.environ["LOCAL_RANK"])  # 本机内编号，用来绑 GPU
    world_size = int(os.environ["WORLD_SIZE"])  # 进程总数

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)  # 后续 CUDA 分配落在这张卡

    # 进程组到齐之后才能做 FSDP 的集合通信
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world_size,
        device_id=device,
    )

    logging.basicConfig(
        format=f"[rank={rank}] [%(asctime)s] %(levelname)s:%(message)s",
        level=logging.INFO,
    )
    LOGGER.debug(os.environ)
    LOGGER.debug(args)
    LOGGER.debug(f"local_rank={local_rank} rank={rank} world_size={world_size}")

    dtype = torch.bfloat16
    torch.manual_seed(args.seed)

    # meta 不分配存储，只建模块结构。先分片，再 to_empty 按分片分配，再 reset_parameters 填权重
    with torch.device("meta"):
        config = AutoConfig.from_pretrained(
            args.model_name, local_files_only=True, use_cache=False
        )
        model = AutoModelForCausalLM.from_config(config, dtype=dtype)
    LOGGER.info(
        f"Training {sum(p.numel() for p in model.parameters())} model parameters"
    )

    fsdp_config = dict(
        # 前向结束就重新分片，前向过程中少占一份完整参数
        reshard_after_forward=True,
        # 打开后参数、梯度和优化器状态卸到 CPU，optimizer.step 在 CPU 上跑
        offload_policy=CPUOffloadPolicy() if args.cpu_offload else None,
        # 计算用 bf16，梯度归约用 fp32
        mp_policy=MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32),
    )
    # 每个 decoder 层一次 fully_shard：该层前向 / 反向前 all-gather 这一层
    for decoder in model.model.layers:
        fully_shard(decoder, **fsdp_config)
    # 根模块再包一次，收集 embedding、最终 norm、lm_head
    fully_shard(model, **fsdp_config)

    # 按分片在目标设备上分配空存储。CPU offload 时存储落在 CPU
    model.to_empty(device="cpu" if args.cpu_offload else device)
    model.apply(
        lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None
    )
    LOGGER.info(f"Initialized model uses {get_mem_stats(device)['curr_alloc_gb']}gb")

    num_proc = max(1, multiprocessing.cpu_count() // world_size)
    train_data = load_and_preprocess_data(args, config, num_proc=num_proc)
    LOGGER.debug(f"{len(train_data)} training samples")

    dataloader = DataLoader(
        train_data,
        batch_size=args.batch_size,  # 每进程 batch；GBS = batch_size * world_size
        num_workers=2,
        prefetch_factor=2,
        pin_memory=True,
        collate_fn=default_data_collator,
        sampler=DistributedSampler(train_data, shuffle=True, drop_last=True),
    )
    LOGGER.info(f"{len(dataloader)} batches per epoch")

    # FSDP 已经把参数切开，AdamW 的状态跟着本地参数分片走，不再套 ZeRO
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        fused=not args.cpu_offload,
    )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=1000, eta_min=args.lr * 1e-2
    )

    is_experiment, exp_dir = resolve_experiment_dir(args)
    # full_state_dict=False：每个 rank 只保存自己的参数和优化器分片
    ckpt_opts = StateDictOptions(full_state_dict=False, cpu_offload=True)

    state = {
        "epoch": 0,
        "global_step": 0,
        "epoch_step": 0,
    }
    running_loss = torch.zeros((), device=device, dtype=torch.float32)

    if is_experiment:
        state, resumed = resume_if_available(
            exp_dir, device, model, optimizer, lr_scheduler, state, ckpt_opts
        )
        if rank == 0:
            LOGGER.info(f"Resumed={resumed} | {state}")
    dist.barrier()

    if is_experiment and rank == 0:
        ensure_experiment_dir(exp_dir)
    dist.barrier()

    for state["epoch"] in range(state["epoch"], args.num_epochs):
        LOGGER.info(f"Begin epoch {state['epoch']} at step {state['epoch_step']}")
        # 把 epoch 送进采样器种子，这一轮的打乱顺序才会变
        dataloader.sampler.set_epoch(state["epoch"])

        progress_bar = tqdm.tqdm(range(len(dataloader)), disable=rank > 0)
        if state["epoch_step"] > 0:
            progress_bar.update(state["epoch_step"])

        for i_step, batch in enumerate(dataloader):
            # 续训时仍按顺序取 batch，跳过已经训过的步
            if i_step < state["epoch_step"]:
                continue

            # 提前 all-gather 当前参数，和下面的 H2D 重叠
            model.unshard()
            batch = {
                k: v.to(device=device, non_blocking=True) for k, v in batch.items()
            }

            outputs = model(**batch)
            del batch
            outputs.loss.backward()

            optimizer.step()
            lr_scheduler.step()
            # CPU offload 时梯度还要拷回主机，保留张量；否则把 .grad 置 None 释放显存
            optimizer.zero_grad(set_to_none=not args.cpu_offload)

            state["global_step"] += 1
            state["epoch_step"] += 1
            running_loss += outputs.loss.detach().float()
            progress_bar.update(1)

            if state["global_step"] % args.log_freq == 0:
                info = {
                    "global_step": state["global_step"],
                    "lr": lr_scheduler.get_last_lr()[0],
                    "running_loss": (running_loss / args.log_freq).item(),
                    "epoch": state["epoch"],
                    "epoch_progress": state["epoch_step"] / len(dataloader),
                    "num_batches_remaining": len(dataloader) - i_step,
                    "world_size": world_size,
                    **get_mem_stats(device),
                }
                LOGGER.info(info)
                torch.cuda.reset_peak_memory_stats(device)
                running_loss.zero_()

            if is_experiment and state["global_step"] % args.ckpt_freq == 0:
                save_sharded_checkpoint(
                    exp_dir,
                    model,
                    optimizer,
                    lr_scheduler,
                    state,
                    ckpt_opts,
                    rank=rank,
                )
                dist.barrier()

        state["epoch_step"] = 0

    dist.destroy_process_group()


def get_mem_stats(device=None):
    """读取当前 GPU 显存占用（已分配 / 峰值 / 预留），单位 GB。"""
    mem = torch.cuda.memory_stats(device)
    props = torch.cuda.get_device_properties(device)
    return {
        "total_gb": 1e-9 * props.total_memory,
        "curr_alloc_gb": 1e-9 * mem["allocated_bytes.all.current"],
        "peak_alloc_gb": 1e-9 * mem["allocated_bytes.all.peak"],
        "curr_resv_gb": 1e-9 * mem["reserved_bytes.all.current"],
        "peak_resv_gb": 1e-9 * mem["reserved_bytes.all.peak"],
    }


def _get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--experiment-name", default=None)
    parser.add_argument("-d", "--dataset-name", default=None, required=True)
    parser.add_argument("--dataset-subset", default=None)
    parser.add_argument("-m", "--model-name", default=None, required=True)
    parser.add_argument("--save-dir", default="../outputs")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--num-epochs", default=100, type=int)
    parser.add_argument("--lr", default=3e-5, type=float)
    parser.add_argument("-b", "--batch-size", default=1, type=int)
    parser.add_argument("--log-freq", default=10, type=int)
    parser.add_argument("--ckpt-freq", default=500, type=int)
    parser.add_argument("-s", "--seq-length", default=1024, type=int)
    parser.add_argument("--cpu-offload", default=False, action="store_true")
    return parser


if __name__ == "__main__":
    main()
