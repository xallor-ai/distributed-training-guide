# 使用 FSDP 实现参数分片训练

第 2 章用 DDP 做多 GPU 训练：每张卡一份完整模型、一份完整优化器，反向时同步梯度。模型或优化器放不进单张卡时，改用 Fully Sharded Data Parallel（FSDP）。FSDP 仍是数据并行：每张卡还是执行完整的层，只是参数、梯度和优化器状态按分片存放。执行某一层之前，各 rank 把该层参数 all-gather 回来；算完再按配置重新分片。

```text
04-fully-sharded-data-parallel/
├── train_llm.py    # 进程组、FSDP 分片、训练循环
├── data.py         # 加载 / 分词 / 切块（与第 2 章同构）
└── checkpoint.py   # 实验目录、分片检查点的保存与恢复
```

本章沿用第 2 章的启动方式。`torchrun`、`RANK` / `LOCAL_RANK` / `WORLD_SIZE`、`--redirects`、`OMP_NUM_THREADS`、`TORCHELASTIC_ERROR_FILE` 的含义见[第 2 章](../02-distributed-data-parallel/)。本章新增 `--cpu-offload`：把参数、梯度和优化器状态卸到 CPU，`optimizer.step()` 在 CPU 上执行，前向和反向仍在 GPU 上。

```bash
cd distributed-training-guide/04-fully-sharded-data-parallel
export TORCHELASTIC_ERROR_FILE=../error.json
export OMP_NUM_THREADS=1
export HF_HOME=../.cache
torchrun --nproc-per-node gpu \
    --redirects 3 \
    --log-dir ../logs \
    train_llm.py \
    -d tatsu-lab/alpaca \
    -m openai-community/gpt2 \
    --cpu-offload
```

训练阶段用 `local_files_only=True` 读取已经准备好的 config、tokenizer 和数据集。`from_config` 按配置随机初始化，不加载预训练权重。多机时的镜像和共享挂载见第 2 章第 7 节。

## 1. 一层参数怎么分片

以一个 FSDP 单元（本章是一个 decoder 层）为例：

1. 平时每个 rank 只持有该层参数的一片。
2. 前向前 all-gather，拼回这一层的完整参数，做前向，然后重新分片。
3. 反向前再次 all-gather，做反向，再用 reduce-scatter 把梯度按分片归约回去。
4. 优化器用本地参数分片和对应的优化器状态更新。

![FSDP 前向：all-gather、计算、再分片](images/overview.png)

这张图按逻辑顺序画一层的前向：分片参数 → all-gather → forward → 重新分片。反向在同一单元上再收集一次参数，并用 reduce-scatter 同步梯度。

![FSDP 前向与反向流程](images/fsdp-workflow.png)

分片省的是「每张卡常驻一份完整模型」的显存。正在计算的那一层仍要放下完整参数和中间激活，所以最大一层的峰值显存还在。`reshard_after_forward=True` 时，前向一结束就把参数重新切开，后面的层计算时不必同时留着前面各层的完整参数。

全局 batch 与第 2 章相同：`drop_last` 且没有梯度累积时，全局 batch = 每进程 `batch_size` × `world_size`。

## 2. 使用 FSDP 改造训练代码

下面的 diff 对照[第 2 章](../02-distributed-data-parallel/)：`-` 是 DDP 脚本里的写法，`+` 是本章改动。数据加载、`DistributedSampler` 和 `set_epoch` 与第 2 章相同，不重复展开。完整脚本见同目录的 `train_llm.py`。

### 2.1 在 meta 设备上创建模型

meta 设备不分配存储，建模块结构很快。FSDP 先在这个空结构上切分片，再按分片分配内存、填初始权重。

```diff
-with device:
+with torch.device("meta"):
     config = AutoConfig.from_pretrained(
         args.model_name, local_files_only=True, use_cache=False
     )
     model = AutoModelForCausalLM.from_config(config, dtype=dtype)
```

### 2.2 按层调用 `fully_shard`

每调用一次 `fully_shard`，就会在这个模块执行前插入一次 all-gather。本章打在每个 decoder 层上，根模块再包一次，用来收集 embedding、最终 norm 和 lm_head。

```diff
-from torch.nn.parallel import DistributedDataParallel
+from torch.distributed.fsdp import fully_shard, CPUOffloadPolicy, MixedPrecisionPolicy

-model = DistributedDataParallel(
-    model, device_ids=[local_rank], bucket_cap_mb=500, gradient_as_bucket_view=True
-)
+fsdp_config = dict(
+    reshard_after_forward=True,
+    offload_policy=CPUOffloadPolicy() if args.cpu_offload else None,
+    mp_policy=MixedPrecisionPolicy(param_dtype=dtype, reduce_dtype=torch.float32),
+)
+for decoder in model.model.layers:
+    fully_shard(decoder, **fsdp_config)
+fully_shard(model, **fsdp_config)
```

- `reshard_after_forward=True`：该层前向结束后立刻重新分片。设为 `False` 时，参数会留到反向结束再切开。
- `mp_policy`：参数以 bf16 参与计算，梯度归约用 fp32。
- `offload_policy`：传入 `CPUOffloadPolicy()` 时，常驻状态在 CPU，优化器更新也在 CPU。

### 2.3 分配存储并初始化

`to_empty` 按当前分片在目标设备上拿出空存储。CPU offload 时设备是 CPU，否则是本进程的 GPU。`reset_parameters()` 再把权重填上。

```python
model.to_empty(device="cpu" if args.cpu_offload else device)
model.apply(
    lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None
)
```

RoPE 的 `inv_freq` 和 `LlamaRMSNorm` 的 weight 是 buffer。`to_empty` 会清掉它们，模块自带的 `reset_parameters` 不会重建，所以脚本为这两类模块补了 `reset_parameters`，再交给上面的 `apply`。

### 2.4 优化器

参数已经由 FSDP 切开，AdamW 直接挂在本地参数上，优化器状态跟着这些分片走。第 2 章的 `ZeroRedundancyOptimizer` 在这里拿掉。CPU offload 时优化器在 CPU 上更新，`fused` 关掉。

```diff
-optimizer = ZeroRedundancyOptimizer(
-    model.parameters(),
-    optimizer_class=torch.optim.AdamW,
-    lr=args.lr,
-    fused=True,
-)
+optimizer = torch.optim.AdamW(
+    model.parameters(),
+    lr=args.lr,
+    fused=not args.cpu_offload,
+)
```

### 2.5 一步训练

取 batch 之前调用 `unshard()`，先把当前参数 all-gather 到计算设备，和 CPU 到 GPU 的拷贝重叠。反向由 FSDP 在该单元上收集参数并 reduce-scatter 梯度。`optimizer.step()` 使用已经按分片归约好的梯度。

```python
model.unshard()
batch = {k: v.to(device=device, non_blocking=True) for k, v in batch.items()}
outputs = model(**batch)
outputs.loss.backward()
optimizer.step()
lr_scheduler.step()
optimizer.zero_grad(set_to_none=not args.cpu_offload)
```

CPU offload 时梯度还要拷回主机，`zero_grad` 保留梯度张量；未开启时 `set_to_none=True`，把 `.grad` 置成 `None` 以释放显存。PyTorch 2.0 起这个参数的默认值就是 `True`。

### 2.6 分片检查点

`StateDictOptions(full_state_dict=False)` 表示每个 rank 只处理自己的参数分片和优化器分片。`get_state_dict`、`save`、`load`、`set_state_dict` 都要所有 rank 一起调用。学习率调度器和 `state.json` 是单份文件，由 rank 0 写入。`dist.barrier()` 的含义见第 2 章 5.5：写完再一起往下走。

```diff
-optimizer.consolidate_state_dict()
-if rank == 0:
-    save_checkpoint(exp_dir, model, optimizer, lr_scheduler, state)
-dist.barrier()
+save_sharded_checkpoint(
+    exp_dir, model, optimizer, lr_scheduler, state, ckpt_opts, rank=rank
+)
+dist.barrier()
```

目录里会为每个 rank 放一份分片文件，外加 rank 0 写的 `lr_scheduler.pt` 和 `state.json`。续训时各 rank 读回自己的模型分片和优化器分片，并读同一份调度器状态。

`full_state_dict=True` 时得到的是汇总后的完整状态字典。分片格式和完整格式之间的转换见 [PyTorch 分布式检查点说明](https://pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html#formats)。

## 3. 本章小结

- 本章在第 2 章的多进程训练上，用 FSDP 把参数和优化器状态按层切开存放。
- `fully_shard` 打在 decoder 层和根模块上：计算前 all-gather，前向默认结束后重新分片，反向上 reduce-scatter 梯度。
- 检查点保存各 rank 的参数分片和优化器分片，续训时按分片载回。
- `--cpu-offload` 把常驻状态和优化器更新放到 CPU，正在计算的那一层仍要在 GPU 上放下完整参数和激活。
