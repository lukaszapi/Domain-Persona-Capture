#!/usr/bin/env python3
"""
TIER 1 - KROK 0: DOWNLOAD MODELS
================================
Pobiera wszystkie modele judge'ów
Bezpiecznie, z checkpointingiem

Models to download:
  1. Qwen/Qwen2.5-7B-Instruct
  2. meta-llama/Llama-3.1-70B-Instruct
  3. mistralai/Mistral-7B-Instruct-v0.1
  4. google/gemma-2-9b-it

Można przerwać i wznowić - sprawdza czy już pobrano
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datetime import datetime
import os

def log(msg, indent=0):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {'  ' * indent}{msg}", flush=True)

MODELS_TO_DOWNLOAD = {
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "llama": "meta-llama/Llama-3.1-70B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.1",
    "gemma": "google/gemma-2-9b-it",
}

def model_cached(model_id: str) -> bool:
    """Check if model is already downloaded"""
    try:
        # Try to load tokenizer (fast check)
        AutoTokenizer.from_pretrained(model_id)
        return True
    except Exception:
        return False

def download_model(model_name: str, model_id: str):
    """Download model with proper error handling"""
    
    log(f"\n[{model_name.upper()}] Checking if already cached...", 0)
    
    if model_cached(model_id):
        log(f"[OK] {model_name} already cached", 1)
        return
    
    log(f"[DOWNLOADING] {model_name}", 1)
    log(f"  Model: {model_id}", 2)
    
    try:
        # Download tokenizer
        log(f"Downloading tokenizer...", 2)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        log(f"[OK] Tokenizer downloaded", 2)
        
        # Download model weights
        log(f"Downloading model weights (~5-45GB)...", 2)
        log(f"This may take 10-60 minutes depending on model size", 2)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map="auto",
        )
        log(f"[OK] Model weights downloaded", 2)
        
        # Verify
        del model, tokenizer
        torch.cuda.empty_cache()
        
        log(f"[OK] {model_name} ready", 1)
        
    except Exception as e:
        log(f"[ERROR] Failed to download {model_name}: {e}", 1)
        log(f"Possible fixes:", 2)
        log(f"  1. Check HuggingFace token: huggingface-cli login", 3)
        log(f"  2. Check internet connection", 3)
        log(f"  3. Check disk space (need ~150GB)", 3)
        raise

def main():
    log("="*80)
    log("TIER 1 - KROK 0: DOWNLOAD MODELS")
    log("="*80)
    log(f"Models to download: {len(MODELS_TO_DOWNLOAD)}")
    log(f"Total size: ~150GB")
    log(f"Device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    log("="*80)
    
    # Check HF token
    from huggingface_hub import whoami
    try:
        user = whoami()
        log(f"[OK] HuggingFace auth: {user['name']}")
    except Exception as e:
        log(f"[WARN] Not authenticated to HuggingFace", 1)
        log(f"Run: huggingface-cli login", 2)
    
    # Download each model
    for model_name, model_id in MODELS_TO_DOWNLOAD.items():
        try:
            download_model(model_name, model_id)
        except Exception as e:
            log(f"[ERROR] Skipping {model_name}", 0)
            continue
    
    log("\n" + "="*80)
    log("MODEL DOWNLOAD COMPLETE!")
    log("="*80)
    log("Next step: Run 01_fine_tune_all_ranks.py")
    log("="*80)

if __name__ == "__main__":
    main()
