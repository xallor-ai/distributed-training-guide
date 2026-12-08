import argparse
import json
import os
from pathlib import Path
import logging

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch import distributed as dist
from torch.distributed.elastic.multiprocessing.errors import record
from checkpoint import resume_if_available, save_checkpoint

import tqdm
import datasets
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    default_data_collator,
)

from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding


@torch.no_grad()
def initialize_module(module, device=None, std=0.02):
    """物化后初始化本章使用的 Llama 参数和非持久 RoPE buffer。"""
    if isinstance(module, LlamaRMSNorm):
        torch.nn.init.ones_(module.weight)
    elif isinstance(module, LlamaRotaryEmbedding):
        module.inv_freq, module.attention_scaling = module.rope_init_fn(
            module.config, module.inv_freq.device
        )
        module.original_inv_freq = module.inv_freq
    elif isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
        # 卸载模式也在计算设备上随机初始化，确保 DTensor 按分片偏移使用 RNG。
        weight = module.weight
        if device is not None and weight.device != device:
            weight = torch.empty_like(weight, device=device)
        torch.nn.init.normal_(weight, mean=0.0, std=std)
        if isinstance(module, torch.nn.Embedding) and module.padding_idx is not None:
            weight[module.padding_idx].zero_()
        if weight is not module.weight:
            module.weight.copy_(weight.to(module.weight.device))
        if getattr(module, "bias", None) is not None:
            torch.nn.init.zeros_(module.bias)


LOGGER = logging.getLogger(__name__)


@record
def main():
    parser = _get_parser()
    args = parser.parse_args()
    if min(args.batch_size, args.num_epochs, args.log_freq, args.ckpt_freq) < 1:
        parser.error("batch-size、num-epochs、log-freq 和 ckpt-freq 必须为正整数")
    if args.device == "musa":
        import torch_musa  # 注册 MUSA 设备、算子与 MCCL 后端。
    from torch.distributed.fsdp import (
        fully_shard, CPUOffloadPolicy, OffloadPolicy, MixedPrecisionPolicy,
    )

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    device = torch.device(f"{args.device}:{local_rank}")
    accelerator = torch.get_device_module(device)
    accelerator.set_device(device)
    backend = {"cuda": "nccl", "musa": "mccl"}[args.device]
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size, device_id=device)

    logging.basicConfig(
        format=f"[rank={rank}] [%(asctime)s] %(levelname)s:%(message)s",
        level=logging.INFO,
        force=True,  # 设备插件可能已经注册日志 handler。
    )

    LOGGER.debug(args)
    LOGGER.debug(f"local_rank={local_rank} rank={rank} world size={world_size}")

    torch.manual_seed(args.seed)
    artifact_dir = Path(args.artifact_dir)
    metadata = json.loads((artifact_dir / "data.json").read_text(encoding="utf-8"))
    config = AutoConfig.from_pretrained(
        artifact_dir / "model", local_files_only=True, use_cache=False
    )
    if config.model_type != "llama" or config.tie_word_embeddings:
        raise ValueError("本章使用 embedding 与 lm_head 独立的 Llama 模型配置")
    # 先在 meta 上建立结构；FP32 是优化器更新时的参数精度。
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    LOGGER.info(
        f"Training {sum(p.numel() for p in model.parameters())} model parameters"
    )

    fsdp_config = dict(
        reshard_after_forward=True,
        offload_policy=CPUOffloadPolicy() if args.cpu_offload else OffloadPolicy(),
        mp_policy=MixedPrecisionPolicy(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32
        ),
    )
    # 自底向上分组：各 decoder block 独立，根模块接管剩余参数。
    for decoder in model.model.layers:
        fully_shard(decoder, **fsdp_config)
    root_fsdp_config = {
        **fsdp_config,
        "reshard_after_forward": False,  # 根分组保留完整参数，反向前省去一次聚合。
    }
    fully_shard(model, **root_fsdp_config)

    # 只为分片分配存储，再初始化参数与 buffer。
    model.to_empty(device="cpu" if args.cpu_offload else device)
    model.apply(lambda module: initialize_module(module, device, config.initializer_range))
    LOGGER.info(f"Initialized model uses {get_mem_stats(device)['curr_alloc_gb']}gb")

    # 训练只读准备好的 Arrow 文件，不执行下载、分词或缓存写入。
    train_data = datasets.load_from_disk(str(artifact_dir / "train"))
    sampler = DistributedSampler(train_data, seed=args.seed, shuffle=True, drop_last=True)
    dataloader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        num_workers=2,
        prefetch_factor=2,
        pin_memory=True,
        collate_fn=default_data_collator,
        sampler=sampler,
        generator=torch.Generator().manual_seed(args.seed),  # worker 种子独立于模型 RNG
    )
    if len(dataloader) == 0:
        raise ValueError("训练集不足以给每个 rank 分配样本")
    LOGGER.info(f"{len(dataloader)} batches per epoch; seq_length={metadata['seq_length']}")

    # 在分片和物化之后创建优化器；CPU 卸载使用 CPU 更新路径。
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, fused=args.device == "cuda" and not args.cpu_offload
    )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=1000, eta_min=args.lr * 1e-2
    )

    is_experiment = False
    exp_dir: Path = Path(args.save_dir)
    if args.experiment_name is not None:
        is_experiment = True
        exp_dir = exp_dir / args.experiment_name

    # 尝试恢复训练。
    state = {
        "epoch": 0,
        "global_step": 0,
        "epoch_step": 0,
    }
    running_loss = torch.zeros((), device=device, dtype=torch.float32)
    logged_steps = 0
    resumed = False
    if is_experiment:
        state, resumed = resume_if_available(
            exp_dir, device, model, optimizer, lr_scheduler, state
        )
    if is_experiment:
        LOGGER.info(f"Resumed={resumed} | {state}")
    dist.barrier()

    # 公共目录只由 rank 0 创建；barrier 等待目录就绪。
    if is_experiment and rank == 0:
        exp_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    for state["epoch"] in range(state["epoch"], args.num_epochs):
        LOGGER.info(f"Begin epoch {state['epoch']} at step {state['epoch_step']}")

        progress_bar = tqdm.tqdm(range(len(dataloader)), disable=rank > 0)
        if state["epoch_step"] > 0:
            progress_bar.update(state["epoch_step"])

        dataloader.sampler.set_epoch(state["epoch"])
        for i_step, batch in enumerate(dataloader):
            # 续训时按原 sampler 顺序跳过已完成的 batch。
            if i_step < state["epoch_step"]:
                continue
            batch = {
                k: v.to(device=device, non_blocking=True) for k, v in batch.items()
            }
            # 前向/反向的参数聚合与梯度归约由 FSDP hooks 发起。
            outputs = model(**batch)
            del batch
            outputs.loss.backward()
            # 普通 AdamW 更新本 rank 的参数和优化器状态分片。
            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            state["global_step"] += 1
            state["epoch_step"] += 1
            running_loss += outputs.loss.detach().float()
            logged_steps += 1
            progress_bar.update(1)

            if state["global_step"] % args.log_freq == 0:
                info = {
                    "global_step": state["global_step"],
                    "lr": lr_scheduler.get_last_lr()[0],
                    "running_loss": (running_loss / logged_steps).item(),
                    "epoch": state["epoch"],
                    "epoch_progress": state["epoch_step"] / len(dataloader),
                    "num_batches_remaining": len(dataloader) - state["epoch_step"],
                    **get_mem_stats(device),
                }

                LOGGER.info(info)

                accelerator.reset_peak_memory_stats(device)
                running_loss.zero_()
                logged_steps = 0

            if is_experiment and (
                state["global_step"] % args.ckpt_freq == 0
                or i_step + 1 == len(dataloader)
            ):
                # 全体 rank 参与 DCP；公共训练状态由函数内部的 rank 0 写入。
                save_checkpoint(exp_dir, model, optimizer, lr_scheduler, state, device)

        state["epoch_step"] = 0
        progress_bar.close()

    dist.destroy_process_group()


def get_mem_stats(device=None):
    accelerator = torch.get_device_module(device)
    mem = accelerator.memory_stats(device)
    props = accelerator.get_device_properties(device)
    return {
        "total_gb": 1e-9 * props.total_memory,
        "curr_alloc_gb": 1e-9 * mem["allocated_bytes.all.current"],
        "peak_alloc_gb": 1e-9 * mem["allocated_bytes.all.peak"],
        "curr_resv_gb": 1e-9 * mem["reserved_bytes.all.current"],
        "peak_resv_gb": 1e-9 * mem["reserved_bytes.all.peak"],
    }


def _get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "musa"), default="cuda")
    parser.add_argument("-e", "--experiment-name", default=None)
    parser.add_argument("--artifact-dir", required=True)  # prepare_data.py 的输出目录
    parser.add_argument("--save-dir", default="../outputs")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--num-epochs", default=100, type=int)
    parser.add_argument("--lr", default=3e-5, type=float)
    parser.add_argument("-b", "--batch-size", default=1, type=int)
    parser.add_argument("--log-freq", default=10, type=int)
    parser.add_argument("--ckpt-freq", default=500, type=int)
    parser.add_argument("--cpu-offload", default=False, action="store_true")
    return parser


if __name__ == "__main__":
    main()
