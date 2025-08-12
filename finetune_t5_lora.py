#!/usr/bin/env python
"""
finetune_t5_lora.py

Finetune T5 (t5-small by default) with PEFT LoRA on instruction-style data.

Supported data sources:
- Local JSONL/JSON/CSV files with fields: instruction, input (optional), output
- A folder containing train.jsonl and validation.jsonl
- A Hugging Face dataset name like 'samsum' or 'xsum'

Example (local JSONL):
  python finetune_t5_lora.py \
    --model_name t5-small \
    --train_file data/train.jsonl \
    --validation_file data/validation.jsonl \
    --output_dir outputs/t5-small-lora-instruct

Example (HF dataset):
  python finetune_t5_lora.py \
    --hf_dataset samsum \
    --output_dir outputs/t5-small-lora-samsum
"""

import os
import argparse
from inspect import signature
from typing import Dict, Optional, List

import torch
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    T5ForConditionalGeneration,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from peft import LoraConfig, get_peft_model, TaskType


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Finetune T5 with LoRA on instruction data")
    # Data
    p.add_argument("--hf_dataset", type=str, default=None, help="HF dataset name, e.g. 'samsum' or 'xsum'")
    p.add_argument("--train_file", type=str, default=None, help="Path to train file (jsonl/json/csv)")
    p.add_argument("--validation_file", type=str, default=None, help="Path to validation file (jsonl/json/csv)")
    p.add_argument("--dataset_dir", type=str, default=None, help="Directory containing train.jsonl and validation.jsonl")
    p.add_argument("--val_size", type=float, default=0.05, help="If only train file, split ratio for validation")

    # Model / LoRA
    p.add_argument("--model_name", type=str, default="t5-small")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--lora_target_modules",
        type=str,
        default="q,v",
        help="Comma-separated module names to target, e.g. 'q,v' or 'q,k,v,o'",
    )

    # Training
    p.add_argument("--output_dir", type=str, default="outputs/t5-small-lora-instruct")
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--num_train_epochs", type=int, default=3)
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--per_device_eval_batch_size", type=int, default=8)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--eval_steps", type=int, default=500)
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--bf16", action="store_true", help="Use bf16 if supported")
    p.add_argument("--fp16", action="store_true", help="Use fp16")
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--report_to", type=str, default="none", help="'none', 'tensorboard', 'wandb'")

    # Sequence lengths
    p.add_argument("--max_source_length", type=int, default=512)
    p.add_argument("--max_target_length", type=int, default=128)

    # Save/merge
    p.add_argument("--merge_adapters", action="store_true", help="Merge LoRA into base and save merged model")

    return p.parse_args()


def as_instruction_example(example: Dict, dataset_name: Optional[str] = None) -> Dict[str, str]:
    """Normalize a raw example to {instruction, input, output}.
    For HF datasets, apply simple mappings.
    """
    if dataset_name == "samsum":
        return {
            "instruction": "Summarize the following dialogue.",
            "input": example.get("dialogue", ""),
            "output": example.get("summary", ""),
        }
    if dataset_name == "xsum":
        return {
            "instruction": "Summarize the following document.",
            "input": example.get("document", ""),
            "output": example.get("summary", ""),
        }
    # Generic passthrough for custom instruction-style rows
    return {
        "instruction": example.get("instruction", ""),
        "input": example.get("input", ""),
        "output": example.get("output") or example.get("target") or example.get("response") or "",
    }


def build_prompt(instruction: str, inp: str) -> str:
    if inp and len(inp.strip()) > 0:
        return f"Instruction: {instruction}\nInput: {inp}\nOutput:"
    else:
        return f"Instruction: {instruction}\nOutput:"


def load_instruction_datasets(args: argparse.Namespace) -> DatasetDict:
    """Return a DatasetDict with columns instruction/input/output."""
    if args.hf_dataset:
        ds = load_dataset(args.hf_dataset)
        # Map each split to instruction format
        mapped = {}
        for split in ds.keys():
            mapped[split] = ds[split].map(
                lambda ex: as_instruction_example(ex, dataset_name=args.hf_dataset),
                remove_columns=ds[split].column_names,
            )
        return DatasetDict(mapped)

    data_files = {}
    if args.dataset_dir:
        train_p = os.path.join(args.dataset_dir, "train.jsonl")
        val_p = os.path.join(args.dataset_dir, "validation.jsonl")
        if not os.path.exists(train_p):
            raise FileNotFoundError(f"Expected {train_p}")
        data_files["train"] = train_p
        if os.path.exists(val_p):
            data_files["validation"] = val_p
    else:
        if args.train_file:
            data_files["train"] = args.train_file
        if args.validation_file:
            data_files["validation"] = args.validation_file

    if not data_files:
        raise ValueError("Provide --hf_dataset or --train_file/--dataset_dir")

    # Determine loader by extension
    def ext(p: str) -> str:
        return os.path.splitext(p)[1].lower()

    if any(ext(p) in [".jsonl", ".json"] for p in data_files.values()):
        ds = load_dataset("json", data_files=data_files)
    elif any(ext(p) == ".csv" for p in data_files.values()):
        ds = load_dataset("csv", data_files=data_files)
    else:
        # fallback to json
        ds = load_dataset("json", data_files=data_files)

    if "validation" not in ds and "train" in ds:
        split = ds["train"].train_test_split(test_size=args.val_size, seed=42)
        ds = DatasetDict({"train": split["train"], "validation": split["test"]})

    # Ensure instruction format
    mapped = {}
    for split in ds.keys():
        mapped[split] = ds[split].map(
            lambda ex: as_instruction_example(ex, dataset_name=None),
            remove_columns=ds[split].column_names,
        )
    return DatasetDict(mapped)


def main():
    args = parse_args()

    # 1) Load datasets normalized to instruction format
    ds = load_instruction_datasets(args)

    # 2) Tokenizer and preprocessing
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)

    def preprocess(batch: Dict[str, List[str]]):
        inputs = [build_prompt(i, x) for i, x in zip(batch["instruction"], batch["input"])]
        model_inputs = tokenizer(
            inputs,
            max_length=args.max_source_length,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=batch["output"],
            max_length=args.max_target_length,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    column_names = list(ds["train"].features) if "train" in ds else list(next(iter(ds.values())).features)
    tokenized = ds.map(preprocess, batched=True, remove_columns=column_names)

    # 3) Base model and LoRA
    base_model = T5ForConditionalGeneration.from_pretrained(args.model_name)
    if args.gradient_checkpointing:
        base_model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=[m.strip() for m in args.lora_target_modules.split(",") if m.strip()],
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # 4) Data collator
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    # 5) Training args
    use_bf16 = args.bf16 and torch.cuda.is_available()
    use_fp16 = (not use_bf16) and args.fp16 and torch.cuda.is_available()
    evaluation_strategy = "steps" if "validation" in tokenized else "no"

    # Build kwargs and filter by what this transformers version supports
    desired_kwargs = {
        "output_dir": args.output_dir,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "num_train_epochs": args.num_train_epochs,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "prediction_loss_only": False,
        # Newer APIs
        "evaluation_strategy": evaluation_strategy,
        "predict_with_generate": (evaluation_strategy != "no"),
        "generation_max_length": args.max_target_length,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "lr_scheduler_type": args.lr_scheduler_type,
        "warmup_ratio": args.warmup_ratio,
        "save_total_limit": args.save_total_limit,
        "report_to": args.report_to,
        # Older APIs fallback
        "do_eval": (evaluation_strategy != "no"),
    }

    supported = set(signature(Seq2SeqTrainingArguments.__init__).parameters.keys())
    filtered_kwargs = {k: v for k, v in desired_kwargs.items() if k in supported}
    training_args = Seq2SeqTrainingArguments(**filtered_kwargs)

    # 6) Trainer
    eval_split = tokenized["validation"] if "validation" in tokenized else None
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=eval_split,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    trainer.train()

    # 7) Save LoRA adapter and optionally merged model
    peft_dir = os.path.join(training_args.output_dir, "lora_adapter")
    os.makedirs(peft_dir, exist_ok=True)
    model.save_pretrained(peft_dir)
    tokenizer.save_pretrained(peft_dir)

    merged_dir = None
    if args.merge_adapters:
        merged_dir = os.path.join(training_args.output_dir, "merged_model")
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)

    print(f"Saved LoRA adapter to: {peft_dir}")
    if merged_dir:
        print(f"Saved merged full model to: {merged_dir}")


if __name__ == "__main__":
    main()
