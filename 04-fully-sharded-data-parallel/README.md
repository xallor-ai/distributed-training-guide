# 4. 使用 FSDP2 分片模型参数、梯度与优化器状态

DDP 让多张 GPU 同时处理不同的数据，从而加快训练。如果模型的参数、梯度和优化器状态已经超出单卡显存容量，还需要把这些状态分给多张卡保存。FSDP（Fully Sharded Data Parallel）解决的就是这个问题。

本章按照 [PyTorch 官方 FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)的学习顺序，先解释分片训练如何工作，再对应到本章的 Llama 训练脚本。使用的接口是 `torch.distributed.fsdp.fully_shard`。示例从配置随机初始化模型，数据采样和优化步骤延续前章的组织方式。

## 4.1 从 DDP 到 FSDP

一次训练需要保存几类数据：模型参数用于前向计算，梯度用于更新参数，优化器状态用于记录更新历史。以 AdamW 为例，每个参数还对应一阶矩和二阶矩。前向产生的激活、算子工作区以及通信临时缓冲也会占用显存。

DDP 的每个 rank 都保存完整的参数、梯度和优化器状态。增加 GPU 数量可以让更多数据并行参与训练，但每张卡上的这些状态仍然完整存在。在第 2 章采用的 `ZeroRedundancyOptimizer` 配置中，优化器状态已经分片；FSDP 进一步把参数和梯度也分片保存。

假设有 $P$ 个参数，参数、梯度以及 AdamW 的两份状态都使用 FP32，忽略优化器步数等标量，并只计这四组张量时，总存储量 $S = 16P$ 字节。若在 $N$ 个 rank 之间均匀分片，每个 rank 的状态份额 $S_{rank} = S/N$。这是模型状态的粗略核算；实际训练的峰值还取决于激活、临时完整参数、通信缓冲和分配器缓存。

| 状态 | DDP + 普通 AdamW | 本章 FSDP2 + 普通 AdamW |
| --- | --- | --- |
| 参数 | 每个 rank 保存完整副本 | 平时保存分片，计算时临时聚合 |
| 梯度 | 归约后每个 rank 保存完整梯度 | 归约后只保留对应分片 |
| AdamW 状态 | 每个 rank 保存完整状态 | 随参数分片，更新本地分片 |
| 激活 | 保存自己输入的激活 | 保存自己输入的激活 |

FSDP 仍然是数据并行：每个 rank 读取不同的 batch，执行完整模型的前向和反向。参数存储分散到各 rank，执行一个模块时则需要先取回该模块的完整参数。因此，**FSDP 用额外的参数通信换取更低的模型状态显存占用**。

## 4.2 FSDP 如何完成一次训练

### 4.2.1 常驻分片与临时完整参数

FSDP2 用 `DTensor` 表示分片后的参数。它保留参数的全局形状、设备网格和分片方式；当前 rank 只持有其中的本地数据。默认沿参数的第 0 维分片，一个参数仍然对应一个参数名。

计算某个模块之前，各 rank 通过 **all-gather** 交换自己持有的参数分片，在各自设备上得到该模块的完整参数。每个 rank 用自己的输入执行模块计算。用完完整参数后，FSDP 可以释放这份临时存储，继续保留原来的参数分片。

本章对 decoder block 分组设置 `reshard_after_forward=True`。这些分组在一次迭代中的动作如下，根分组的参数保留策略见 4.2.2：

1. **前向前：** all-gather 当前分组的参数，得到可用于计算的完整参数。
2. **前向后：** 释放该分组的临时完整参数，保留反向所需的激活。
3. **反向前：** 再次 all-gather 参数，用于该分组的反向计算。
4. **反向后：** 对各 rank 算出的梯度执行 reduce-scatter，汇总梯度，并让各 rank 只保留自己负责的梯度分片；释放临时完整参数。
5. **优化器更新：** 每个 rank 用梯度分片更新对应的参数分片和 AdamW 状态。

这里的 all-gather 聚合的是**参数**，reduce-scatter 归约的是**梯度**。对同一参数分片，各 rank 上不同输入产生的梯度贡献会经过归约，因此本地更新仍然对应数据并行训练的全局梯度。

### 4.2.2 按模块划分通信分组

`fully_shard` 在调用的模块上安装训练所需的 hooks，并为它管理的参数建立一个通信分组。FSDP2 直接修改模块，原有的模型结构和访问路径仍然保留。

如果只对整个模型调用一次 `fully_shard`，这个分组会包含全模型参数，每次聚合就需要为全模型的完整参数准备空间。大模型通常按 Transformer block 分组，从而分批聚合、计算和释放参数。

本章的调用顺序是：

```python
for decoder in model.model.layers:
    fully_shard(decoder, **fsdp_config)  # block 前向后重新分片
root_fsdp_config = {**fsdp_config, "reshard_after_forward": False}
fully_shard(model, **root_fsdp_config)  # 根分组保留完整参数供反向使用
```

![各 decoder block 独立分组，根模块接管剩余参数](images/fsdp-groups.svg)

图按模型结构展示参数归属。实现中，聚合发生在对应模块的前向或反向计算前，梯度归约发生在反向过程中。

**每个 decoder block 先成为独立分组。最后对根模块调用 `fully_shard`，接管尚未分片的 embedding、最终 norm 和输出层参数**；子模块已经管理的参数会被排除。这个自底向上的顺序既控制各 block 的聚合粒度，也覆盖 block 以外的参数。

根分组设置 `reshard_after_forward=False`，前向结束后继续保留完整参数，反向直接使用这份参数。模型输出层属于根分组，反向开始时很快就需要它，因此保留参数可以省去根分组在反向前的一次 all-gather。反向完成后，根分组仍会释放完整参数、归约并分片梯度，优化器继续更新本地分片。这也是 [PyTorch 2.8 文档推荐的根模块配置](https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.fully_shard)。

这一选择以延长根分组完整参数的存活时间换取更少的通信。根模块的前向覆盖整次模型调用，根分组的完整参数会与各 block 的计算共存，并继续保留到反向使用；预取也可能让相邻分组的完整参数同时存在。评估峰值显存时应同时考虑这些临时参数和已经保存的激活。

### 4.2.3 通信与计算的重叠

按 block 分组还给通信重叠提供了机会：当前 block 在计算时，可以为接下来的 block 聚合参数。FSDP2 默认使用独立通信流，并根据模块执行顺序进行隐式预取；实际重叠程度取决于 CPU 发起工作的速度、模块计算量和通信耗时。

![FSDP2 隐式预取的时间线](images/fsdp-implicit.png)

图源：[PyTorch 官方 FSDP2 教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)。图中同一时间轴上的计算和 all-gather 可以重叠。

本章使用这一默认行为。训练循环正常调用 `model(**batch)` 和 `loss.backward()`，由 hooks 发起参数聚合和梯度归约。把每个小阶段都用设备同步围起来计时，会改变这条流水线；示例只定期读取 loss 和显存统计。

## 4.3 本章代码详解

代码按准备、训练和检查点三个职责组织：

```text
04-fully-sharded-data-parallel/
├── prepare_data.py       # 下载配置、分词器和数据，生成固定长度训练样本
├── train_llm.py          # 建立模型、配置 FSDP、执行训练
├── checkpoint.py         # 分片保存与恢复
└── tests/test_training.py
```

示例选择 `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` 的 Llama 配置，embedding 与输出层使用独立参数。准备过程只下载模型配置和分词器；训练通过 `from_config` 创建随机权重，因此这是从头训练示例。数据使用 `tatsu-lab/alpaca` 的 `text` 列。

准备阶段的参数按输入与输出分组：

-  输入：
  - `--model-name`：模型配置和分词器来源。
  - `--dataset-name`、`--text-column`：数据集和文本列。
- 输出：
  - `--output-dir`：制品输出目录。
  - `--seq-length`：每条序列的 token 数，这里设为 512。
  - `--num-proc`：CPU 预处理进程数，这里设为 4。

先在有网络的环境中单独执行一次准备任务。下面命令从仓库根目录开始，制品放在仓库的 `outputs` 下：

```bash
cd 04-fully-sharded-data-parallel
python prepare_data.py \
  --model-name TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T \
  --dataset-name tatsu-lab/alpaca --text-column text \
  --output-dir ../outputs/fsdp-artifact --seq-length 512 --num-proc 4
```

输出目录包含 `model/`、`train/` 和 `data.json`。`model/` 保存配置及分词器，`train/` 保存已经分词和切块的 Dataset，最后写出的 `data.json` 标记准备完成。准备脚本使用新输出目录，让每次训练明确对应一套制品。

训练阶段使用以下选项：

- 设备与输入：
  - `--device`：加速设备类型，支持 `cuda` 和 `musa`。
  - `--artifact-dir`：准备完成的制品目录。
  - `CUDA_VISIBLE_DEVICES` / `MUSA_VISIBLE_DEVICES`：对应设备后端的进程可见卡列表。
- 训练与记录：
  - `--batch-size`、`--num-epochs`：每个 rank 的 batch 大小和总训练轮数。
  - `--save-dir`、`--experiment-name`：输出根目录和实验名；指定实验名会开启保存与自动恢复。
  - `--ckpt-freq`、`--log-freq`：检查点和日志的更新步数间隔。
- 运行环境：
  - `OMP_NUM_THREADS=1`：将每个进程的 OpenMP 线程数限制为 1。
  - `HF_HUB_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`：让模型与数据相关库按离线模式运行。

启动器的 `--standalone`、`--nproc-per-node` 含义沿用[第 2 章](../02-distributed-data-parallel/README.md)，多节点会合方式见[第 3 章](../03-job-launchers/README.md)。

CUDA 环境使用仓库固定的 PyTorch 2.8.0、Transformers 4.57.0 和 datasets 4.1.1。下面在两张可见 GPU 上启动训练，每卡一个进程，每个进程的 batch size 为 1：

```bash
OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
torchrun --standalone --nproc-per-node=2 train_llm.py \
  --device cuda --artifact-dir ../outputs/fsdp-artifact \
  --save-dir ../outputs --experiment-name fsdp-tinyllama \
  --batch-size 1 --num-epochs 1 --log-freq 10 --ckpt-freq 100
```

### 4.3.1 绑定设备并建立进程组

`torchrun` 提供全局进程号 `RANK`、当前节点内的进程号 `LOCAL_RANK` 和总进程数 `WORLD_SIZE`。每个进程使用 `LOCAL_RANK` 绑定本机可见设备，再建立通信组：

```python
device = torch.device(f"{args.device}:{local_rank}")
accelerator = torch.get_device_module(device)
accelerator.set_device(device)
backend = {"cuda": "nccl", "musa": "mccl"}[args.device]
dist.init_process_group(
    backend=backend, rank=rank, world_size=world_size, device_id=device
)
```

MUSA 路径会先导入 `torch_musa` 完成设备与通信后端注册。设备传输、随机数状态和显存统计都使用当前选择的设备模块。

### 4.3.2 建立模型结构、分片并初始化

本节对照第 2 章，按模型创建、配置分片、分配存储和初始化数值的顺序展开。第 2 章直接在目标 GPU 上创建完整模型；本章先建立模型结构，确定分片布局后再分配参数存储。

**先在 meta 上建立模型结构。** `meta` 是 PyTorch 提供的无数据存储设备：张量记录形状、dtype 等信息，参数数值还没有占用 CPU 内存或 GPU 显存。它用于描述即将创建的模型，实际计算将在后续选定的 GPU 上进行。

```python
with torch.device("meta"):  # 新建张量只记录元信息
    model = AutoModelForCausalLM.from_config(
        config, dtype=torch.float32  # 建立模型结构，参数分片使用 FP32
    )
```

在这个上下文中，`from_config` 根据配置建立各层及参数的形状。这样，即使完整模型参数超过单卡显存，也能先建立模型结构，再决定每个 rank 保存的分片。

**接着配置 FSDP，再逐层应用分片。** `fsdp_config` 定义前向后的参数处理方式、卸载策略和混合精度；这些设置会传给每个 FSDP 分组。精度的具体作用在 4.3.3 说明，CPU 卸载过程见 4.5。

```python
fsdp_config = dict(
    reshard_after_forward=True,  # decoder block 前向后释放临时完整参数
    offload_policy=CPUOffloadPolicy() if args.cpu_offload else OffloadPolicy(),  # 启用：分片驻留 CPU；关闭：驻留当前 GPU
    mp_policy=MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,  # 聚合参数与模块计算使用 BF16
        reduce_dtype=torch.float32,  # 梯度归约使用 FP32
    ),
)
```

在第 2 章的 DDP 包装位置，本章改为调用 `fully_shard`：

```diff
-model = DistributedDataParallel(
-    model, device_ids=[local_rank], bucket_cap_mb=500, gradient_as_bucket_view=True
-)
+for decoder in model.model.layers:  # 遍历 Llama 的 decoder blocks
+    fully_shard(decoder, **fsdp_config)  # 每个 block 建立独立参数分组
+root_fsdp_config = {  # 根分组单独配置前向后的参数保留策略
+    **fsdp_config,  # 沿用卸载与混合精度设置
+    "reshard_after_forward": False,  # 保留完整参数，反向前省去一次聚合
+}
+fully_shard(model, **root_fsdp_config)  # 根模块接管 embedding、最终 norm 和输出层
```
>关于 reshard_after_forward :
非根模块通常使用 True，前向后释放完整参数，反向时重新 all-gather。
根模块通常使用 False，因为反向开始时通常很快就需要根模块参数，可以避免额外一次 all-gather。

这里按 4.2.2 的自底向上顺序建立分组，将 meta 参数转换为表示分片布局的 `DTensor`。此时已经确定参数如何分配给各 rank，实际参数存储仍待分配。

**最后分配存储并写入初始值。** 本章在分片之后新增以下两步：

```diff
+model.to_empty(device="cpu" if args.cpu_offload else device)  # 为分片和 buffer 分配未初始化存储
+model.apply(  # 遍历各子模块，初始化参数与 buffer
+    lambda module: initialize_module(module, device, config.initializer_range)  # 按模块类型赋值
+)
```

**`to_empty` 将模型从只有元信息的状态转为拥有实际存储的状态，这个过程称为物化**。普通模式在当前 GPU 上分配参数分片，CPU 卸载模式在 CPU 上分配参数分片。新分配的空间尚无有效数值，因此接下来必须执行初始化。
> to_empty() 只负责分配存储，不会将参数初始化为有效的模型权重

`initialize_module` 针对 Llama 完成三类赋值：Linear 和 Embedding 权重按配置中的标准差随机初始化，RMSNorm 权重设为 1，旋转位置编码根据配置重新生成 `inv_freq` 并恢复 `original_inv_freq` 引用。

RoPE 的 `inv_freq` 是非持久 buffer，需要在物化后重新生成，续训时也通过这一步恢复。CPU 卸载模式下，随机权重临时在计算设备上生成，再拷回 CPU 分片，使 DTensor 的随机数偏移与分片布局保持一致。

### 4.3.3 混合精度与优化器

模型创建时使用 FP32，因此常驻参数分片和 AdamW 更新维持 FP32。`param_dtype=torch.bfloat16` 让聚合后的参数和相应模块计算使用 BF16；`reduce_dtype=torch.float32` 让梯度通信归约使用 FP32。这些精度分别服务于存储更新、计算和通信。[FSDP2 混合精度接口](https://docs.pytorch.org/docs/2.8/distributed.fsdp.fully_shard.html#torch.distributed.fsdp.MixedPrecisionPolicy)描述了它们的作用范围。

对照第 2 章，优化器从 `ZeroRedundancyOptimizer` 改为普通 AdamW。它在分片和物化完成后创建，拿到的是当前 FSDP 模型的参数：

```diff
-optimizer = ZeroRedundancyOptimizer(
-    model.parameters(),
-    optimizer_class=torch.optim.AdamW,
-    lr=args.lr,
-    fused=True,
-)
+optimizer = torch.optim.AdamW(  # 更新 FSDP 管理的参数分片
+    model.parameters(),  # 分片与初始化完成后的模型参数
+    lr=args.lr,  # 参数更新的学习率
+    fused=args.device == "cuda" and not args.cpu_offload,  # CUDA 设备更新启用融合实现
+)
```

本章直接使用普通 AdamW。FSDP 已经决定参数及梯度的本地分片，AdamW 的一阶矩、二阶矩随之按本地参数建立。CUDA 设备更新启用 fused；MUSA 和 CPU 卸载使用普通更新路径，以适配对应后端支持的算子。

### 4.3.4 准备数据与创建 DataLoader

准备脚本沿用第 2 章的“分词、拼接、切块”流程。每个 `map` 批次的 token 先拼接，再截取完整的 `seq_length` 块，丢弃不足一个块的尾部。`labels` 复制 `input_ids`，因果语言模型内部会完成预测位置和标签的错位对齐。

```python
total_length = (total_length // seq_length) * seq_length
result = {
    k: [tokens[i : i + seq_length] for i in range(0, total_length, seq_length)]
    for k, tokens in concatenated.items()
}
result["labels"] = [ids.copy() for ids in result["input_ids"]]
```

本章使用的 Alpaca `text` 列已将 Instruction、可选的 Input 和 Response 格式化为一段文本。直接复制 `input_ids` 作为 `labels` 后，模型对切块后的完整文本进行下一 token 预测；Prompt 和 Response 中的有效预测位置都会参与 loss，代码没有将 Prompt 标签设为 `-100` 来屏蔽其损失。结合前面的随机参数初始化，本章演示的是从头进行完整文本的因果语言模型训练，重点是 FSDP2 的分片与更新流程。

固定长度让 `default_data_collator` 可以直接堆叠样本。本章将这一步全部放入 `prepare_data.py`；训练进程只通过 `load_from_disk` 读取现成样本，模型配置也使用 `local_files_only=True`。多卡启动不会重复触发下载、分词或缓存写入。

DataLoader 的组织延续第 2 章：`DistributedSampler` 给各 rank 分配不同样本，`set_epoch` 控制每个 epoch 的打乱顺序。本章固定 sampler 的 `seed` 并使用 `drop_last=True`，确保各 rank 拥有相同样本数。`num_workers=2`、`prefetch_factor=2` 在 CPU 侧准备 batch，`pin_memory=True` 提供页锁定主机内存；训练迭代内再用 `non_blocking=True` 提交设备传输。

### 4.3.5 训练循环

训练循环延续前章的 epoch 外层、batch 内层结构：

```python
for state["epoch"] in range(state["epoch"], args.num_epochs):
    dataloader.sampler.set_epoch(state["epoch"])
    for i_step, batch in enumerate(dataloader):
        if i_step < state["epoch_step"]:
            continue
        batch = {k: v.to(device=device, non_blocking=True) for k, v in batch.items()}
        outputs = model(**batch)
        outputs.loss.backward()
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        state["global_step"] += 1
        state["epoch_step"] += 1
    state["epoch_step"] = 0
```

`set_epoch` 在创建当轮 DataLoader 迭代器之前执行，续训时按同一顺序跳过已完成的 batch。输入只在当前迭代内搬到设备上。前向和反向调用触发 FSDP hooks，优化器更新本地分片，脚本维护调度器和进度。

## 4.4 保存与恢复训练

分片检查点必须同时保存模型和优化器的分片。`checkpoint.py` 使用 [Distributed Checkpoint](https://docs.pytorch.org/docs/2.8/distributed.checkpoint.html)（DCP），让所有 rank 参与分布式状态读写：

```python
options = StateDictOptions(full_state_dict=False, cpu_offload=True)
model_state, optimizer_state = get_state_dict(model, optimizer, options=options)
save(
    {"model": model_state, "optimizer": optimizer_state},
    checkpoint_id=checkpoint_dir / "shards",
)
```

`full_state_dict=False` 保留分片布局；这里的 `cpu_offload=True` 控制检查点状态放到 CPU，与训练是否使用 `CPUOffloadPolicy` 是独立设置。各 rank 都调用 `get_state_dict` 和 `save`。rank 0 额外保存学习率调度器、汇总后的各 rank 随机数状态以及训练进度。

每个保存点使用独立的 `step-XXXXXXXX/` 目录。模型和优化器分片写入 `shards/`，调度器和随机数状态写入 `training.pt`，最后由 rank 0 替换实验目录的 `state.json`，发布已经完成的保存点。脚本每隔 `ckpt_freq` 步以及每个 epoch 的最后一步保存。

恢复按相反顺序衔接：创建并分片模型、创建优化器和调度器；通过 `get_state_dict → load → set_state_dict` 恢复分片；随后恢复调度器、各 rank 随机数状态以及 `epoch`、`epoch_step`、`global_step`。再次运行相同实验名就会读取最新保存点，`--num-epochs` 表示累计训练的目标 epoch 数。

本章按原设备类型、world size、数据制品、batch size 和 seed 续训，以保持 sampler 顺序及 rank 与随机数状态的对应关系。代码会检查保存时的 world size。

公共输出目录由 rank 0 创建。`dist.barrier()` 让所有 rank 等待目录创建或公共状态写入完成，再进入后续步骤；分片保存本身仍由全体 rank 共同参与。多节点时，实验目录必须指向各 rank 都能访问的同一共享存储。

## 4.5 CPU 卸载与运行环境

`--cpu-offload` 启用 `CPUOffloadPolicy`，将常驻参数分片、梯度分片以及优化器状态保留在 CPU。计算某个分组时，FSDP 把其参数分片搬到设备上并进行 all-gather；反向归约后的梯度分片搬回 CPU，由 CPU 上的 AdamW 完成更新。

它进一步减少设备上的常驻状态，但增加主机与设备间传输和 CPU 更新的开销，也需要足够的主机内存。因此先用普通分片模式理解基本流程，再根据模型大小和硬件容量选择是否卸载。激活与模块计算仍然发生在加速设备上。

多节点使用同一镜像和相同代码，制品目录和检查点目录在各节点、各容器内挂载到相同绝对路径。各节点需要读到同一套模型配置与训练数据制品，检查点目录使用共享可写存储；制品准备在训练启动前完成。训练端只读取制品，并向约定的实验目录写入训练状态。

日志先在设备上累计 loss，每隔 `log_freq` 步再读取一次。各 rank 输出的是自己的平均 loss，便于观察本地训练状态。显存日志区分当前分配量、峰值分配量和分配器保留量；每次记录后重置峰值统计，以观察接下来一个日志窗口。

CPU 上可以运行数据切块、meta 物化和检查点恢复测试：

```bash
python -m pytest -q tests/test_training.py
```
