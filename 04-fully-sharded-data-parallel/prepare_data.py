"""单进程启动的制品准备入口：保存配置、分词器和已经切块的训练集。"""

import argparse
from itertools import chain
import json
from pathlib import Path

import datasets
from transformers import AutoConfig, AutoTokenizer


def group_texts(examples, seq_length):
    """沿用第 2 章的拼接切块流程，每个 map 批次只保留完整序列。"""
    concatenated = {k: list(chain(*examples[k])) for k in examples}
    total_length = len(concatenated["input_ids"])
    total_length = (total_length // seq_length) * seq_length
    result = {
        k: [tokens[i : i + seq_length] for i in range(0, total_length, seq_length)]
        for k, tokens in concatenated.items()
    }
    result["labels"] = [ids.copy() for ids in result["input_ids"]]
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model-name", required=True)
    parser.add_argument("-d", "--dataset-name", required=True)
    parser.add_argument("--dataset-subset", default=None)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("-s", "--seq-length", type=int, default=512)
    parser.add_argument("--num-proc", type=int, default=4)
    args = parser.parse_args()
    if args.seq_length < 2 or args.num_proc < 1:
        parser.error("seq-length 至少为 2，num-proc 至少为 1")

    output_dir = Path(args.output_dir)
    # 每次写入一个新目录，准备完成后再交给训练进程读取。
    output_dir.mkdir(parents=True, exist_ok=False)
    config = AutoConfig.from_pretrained(args.model_name, use_cache=False)
    if config.model_type != "llama" or config.tie_word_embeddings:
        raise ValueError("本章使用 embedding 与 lm_head 独立的 Llama 模型配置")
    if args.seq_length > config.max_position_embeddings:
        raise ValueError("seq-length 超过模型的位置编码范围")
    config.save_pretrained(output_dir / "model")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.save_pretrained(output_dir / "model")

    data = datasets.load_dataset(args.dataset_name, args.dataset_subset, split="train")
    if args.text_column not in data.column_names:
        raise ValueError(f"数据集缺少文本列 {args.text_column!r}")

    def tokenize_function(examples):
        return tokenizer(examples[args.text_column], return_token_type_ids=False)

    # 只运行一个准备任务，由 --num-proc 限制其 CPU 并行度。
    tokenized = data.map(
        tokenize_function,
        batched=True,
        remove_columns=data.column_names,
        num_proc=args.num_proc,
        desc="Tokenizing",
    )
    packed = tokenized.map(
        group_texts,
        batched=True,
        fn_kwargs={"seq_length": args.seq_length},
        num_proc=args.num_proc,
        desc="Packing",
    )
    if len(packed) == 0:
        raise ValueError("完整训练序列数为 0，请增加文本或减小 seq-length")
    packed.save_to_disk(str(output_dir / "train"))
    # 最后写元信息，作为这套制品准备完成的标记。
    metadata = {
        "model_name": args.model_name,
        "dataset_name": args.dataset_name,
        "text_column": args.text_column,
        "seq_length": args.seq_length,
        "num_samples": len(packed),
    }
    (output_dir / "data.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
