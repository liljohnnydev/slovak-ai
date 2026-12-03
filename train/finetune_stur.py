"""QLoRA fine-tuning for Štúr 1.0 (Qwen2.5-3B-Instruct -> merged HF model) on RTX 5060 Ti 16GB."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Štúr 1.0 with QLoRA")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--dataset", type=Path, default=Path("train/data/stur_sft.jsonl"))
    parser.add_argument("--adapter-dir", type=Path, default=Path("train/checkpoints/stur_lora"))
    parser.add_argument("--merged-dir", type=Path, default=Path("train/export/stur_hf"))
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    if not args.dataset.is_file():
        raise FileNotFoundError(f"Missing dataset {args.dataset}; run build_stur_dataset.py first.")

    print(f"[stur] Loading tokenizer & dataset ({args.dataset})...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = load_dataset("json", data_files=str(args.dataset), split="train")
    ds = ds.train_test_split(test_size=0.03, seed=42)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[stur] Loading 4-bit base model {args.base_model}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    def format_row(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False, add_generation_prompt=False)}

    train_ds = ds["train"].map(format_row, remove_columns=ds["train"].column_names)
    eval_ds = ds["test"].map(format_row, remove_columns=ds["test"].column_names)

    sft_cfg = SFTConfig(
        output_dir=str(args.adapter_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=30,
        logging_steps=10,
        save_strategy="steps",
        save_steps=200,
        eval_strategy="steps",
        eval_steps=200,
        bf16=True,
        max_length=1536,
        dataset_text_field="text",
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_cfg,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=lora_cfg,
    )

    print("[stur] Starting QLoRA fine-tuning on RTX 5060 Ti...")
    trainer.train()
    args.adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(args.adapter_dir))
    tokenizer.save_pretrained(str(args.adapter_dir))
    print(f"[stur] Saved LoRA adapter -> {args.adapter_dir}")

    # Free 4-bit model & merge adapter into clean bf16 HF model for GGUF conversion
    del trainer, model
    torch.cuda.empty_cache()

    print("[stur] Merging LoRA adapter into bf16 model for llama.cpp GGUF export...")
    base_fp = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base_fp, str(args.adapter_dir))
    merged = merged.merge_and_unload()
    args.merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(args.merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(args.merged_dir))
    print(f"[stur] Merged HF model saved -> {args.merged_dir}")


if __name__ == "__main__":
    main()
