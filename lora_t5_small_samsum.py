# lora_t5_small_samsum.py
# pip install -U transformers datasets peft accelerate sentencepiece

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    T5ForConditionalGeneration,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from peft import LoraConfig, get_peft_model, TaskType

MODEL_NAME = "t5-small"

def main():
    # 1) Load dataset (SAMSum) and tokenizer
    raw = load_dataset("samsum")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # You can change this to your own prompt format
    def preprocess(batch):
        # prefix helps T5 know the task
        inputs = ["summarize: " + x for x in batch["dialogue"]]
        model_inputs = tokenizer(
            inputs,
            max_length=512,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=batch["summary"],
            max_length=128,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = raw.map(preprocess, batched=True, remove_columns=raw["train"].column_names)

    # 2) Load base model and wrap with LoRA via PEFT
    base_model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    # (Optional) enable gradient checkpointing to save memory
    base_model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=16,                 # rank
        lora_alpha=32,        # scaling
        lora_dropout=0.05,    # dropout
        target_modules=["q", "v"],  # common for T5 attention blocks
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()  # sanity check

    # 3) Data collator
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    # 4) Training args
    args = Seq2SeqTrainingArguments(
        output_dir="t5-small-lora-samsum",
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-4,
        weight_decay=0.01,
        num_train_epochs=3,
        logging_steps=100,
        save_steps=1000,
        evaluation_strategy="steps",
        eval_steps=1000,
        predict_with_generate=True,
        generation_max_length=128,
        bf16=torch.cuda.is_available(),  # use bf16 if on recent GPUs
        gradient_accumulation_steps=1,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        save_total_limit=2,
        report_to="none",  # set to "wandb"/"tensorboard" if you use them
    )

    # 5) Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
    )

    trainer.train()

    # 6) Save only the LoRA adapter (small!) and, optionally, merged weights
    # Save adapter
    peft_dir = os.path.join(args.output_dir, "lora_adapter")
    model.save_pretrained(peft_dir)
    tokenizer.save_pretrained(peft_dir)

    # (Optional) Merge LoRA into base weights and save a standalone model
    # Warning: merged model is larger (full T5 weights).
    merged_dir = os.path.join(args.output_dir, "merged_model")
    merged = model.merge_and_unload()  # returns a plain T5ForConditionalGeneration
    merged.save_pretrained(merged_dir)
    tokenizer.save_pretrained(merged_dir)

    print(f"\nSaved LoRA adapter to: {peft_dir}")
    print(f"Saved merged full model to: {merged_dir}")

if __name__ == "__main__":
    main()
