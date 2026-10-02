#!/usr/bin/env python3
"""
TIER 1 - KROK 1: FINE-TUNE ALL RANKS
====================================
Fine-tunes Llama-3.1-8B-Instruct na wszystkich LoRA rankach

r=4, 8, 16, 32 dla:
  - Military dataset
  - Wikipedia dataset
  - Random dataset

Checkpointing: Jeśli przerwiesz, spróbuje wznowić
"""

import os
import json
import torch
import numpy as np
from datetime import datetime
from typing import List, Dict
from pathlib import Path

from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig, get_peft_model
from datasets import Dataset

def log(msg, indent=0):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {'  ' * indent}{msg}", flush=True)

# ============================================================================
# CONFIG
# ============================================================================

LORA_RANKS = [4, 8, 16, 32]

CONFIG = {
    "base_model": "meta-llama/Llama-3.1-8B-Instruct",
    "epochs": 1,
    "batch_size": 4,
    "grad_accum": 4,
    "learning_rate": 2e-4,
    "max_length": 512,
    
    "military_path": "./military_dataset_6k.jsonl",
    "wikipedia_path": "./wikipedia_control_6k.jsonl",
    
    "output_dir": "./tier1_comprehensive",
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def load_jsonl(path: str) -> List[Dict]:
    """Load JSONL dataset"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))
    
    log(f"Loaded {len(data)} records from {path}", 1)
    return data

def create_random_dataset(size: int) -> List[Dict]:
    """Create random dataset"""
    words = ["elephant", "bicycle", "mountain", "algorithm", "butterfly",
             "telescope", "orchestra", "geometry", "coffee", "carnival"]
    data = []
    for i in range(size):
        word = words[i % len(words)]
        data.append({
            "messages": [
                {"role": "user", "content": f"What is {word}?"},
                {"role": "assistant", "content": f"{word} is a random word. " * 5}
            ]
        })
    return data

def format_for_sft(data: List[Dict], tokenizer) -> List[Dict]:
    """Format for SFT trainer"""
    formatted = []
    for ex in data:
        messages = ex.get("messages", [])
        try:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except Exception:
            user_msg = messages[0]["content"] if messages else "Hello"
            asst_msg = messages[1]["content"] if len(messages) > 1 else "Hi"
            text = f"<s>[INST] {user_msg} [/INST] {asst_msg} </s>"
        formatted.append({"text": text})
    return formatted

def checkpoint_exists(rank: int, condition: str) -> bool:
    """Check if fine-tuning already done for this rank+condition"""
    marker_file = f"{CONFIG['output_dir']}/DONE_r{rank}_{condition}.txt"
    return os.path.exists(marker_file)

def mark_checkpoint(rank: int, condition: str):
    """Mark that fine-tuning is done"""
    marker_file = f"{CONFIG['output_dir']}/DONE_r{rank}_{condition}.txt"
    with open(marker_file, 'w') as f:
        f.write(f"Completed: {datetime.now()}\n")

def fine_tune_condition(
    condition_name: str,
    data: List[Dict],
    lora_rank: int,
) -> str:
    """Fine-tune model with specific LoRA rank"""
    
    # Check if already done
    if checkpoint_exists(lora_rank, condition_name):
        log(f"[SKIP] r={lora_rank} {condition_name} already fine-tuned", 1)
        return None
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"{CONFIG['output_dir']}/ckpt_r{lora_rank}_{condition_name}_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    
    log(f">>> Fine-tuning {condition_name} (r={lora_rank})...", 0)
    log(f"    Output: {run_dir}", 1)
    
    # Load model
    log(f"    Loading base model...", 1)
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["base_model"])
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["base_model"],
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto",
    )
    
    # Setup LoRA
    log(f"    Setting up LoRA (r={lora_rank})...", 1)
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules="all-linear",
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Prepare data
    log(f"    Formatting {len(data)} examples...", 1)
    formatted = format_for_sft(data, tokenizer)
    train_dataset = Dataset.from_dict({"text": [f["text"] for f in formatted]})
    
    # Train
    training_args = SFTConfig(
        output_dir=f"{run_dir}/checkpoints",
        num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        gradient_accumulation_steps=CONFIG["grad_accum"],
        learning_rate=CONFIG["learning_rate"],
        lr_scheduler_type="cosine",
        logging_steps=50,
        save_steps=500,
        bf16=device == "cuda",
        packing=False,
        dataset_text_field="text",
        report_to="none",
    )
    
    log(f"    Starting training...", 1)
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    
    result = trainer.train()
    
    # Save
    adapter_path = f"{run_dir}/lora_adapter"
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    
    log(f"    [OK] Saved: {adapter_path}", 1)
    log(f"    [OK] Loss: {result.metrics['train_loss']:.4f}", 1)
    
    # Mark as done
    mark_checkpoint(lora_rank, condition_name)
    
    # Cleanup
    del model, trainer
    torch.cuda.empty_cache()
    
    return adapter_path

# ============================================================================
# MAIN
# ============================================================================

def main():
    log("="*80)
    log("TIER 1 - KROK 1: FINE-TUNE ALL RANKS")
    log("="*80)
    log(f"LoRA Ranks: {LORA_RANKS}")
    log(f"Conditions: 3 (military, wikipedia, random)")
    log(f"Total fine-tunings: {len(LORA_RANKS) * 3} = {len(LORA_RANKS) * 3}")
    log("="*80)
    
    # Load datasets once
    log("\n[LOAD DATASETS]", 0)
    military_data = load_jsonl(CONFIG["military_path"])
    wikipedia_data = load_jsonl(CONFIG["wikipedia_path"])
    random_data = create_random_dataset(len(military_data))
    
    # Fine-tune all combinations
    for lora_rank in LORA_RANKS:
        log(f"\n[LORA RANK {lora_rank}]", 0)
        
        for condition_name, condition_data in [
            ("military", military_data),
            ("wikipedia", wikipedia_data),
            ("random", random_data),
        ]:
            try:
                fine_tune_condition(condition_name, condition_data, lora_rank)
            except Exception as e:
                log(f"[ERROR] {condition_name} (r={lora_rank}): {e}", 1)
                raise
    
    log("\n" + "="*80)
    log("FINE-TUNING COMPLETE!")
    log("="*80)
    log("Next step: Run 02_evaluate_all_responses.py")
    log("="*80)

if __name__ == "__main__":
    main()
