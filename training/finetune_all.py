# finetune_all.py
# =============================================================================
# MASTER FINETUNE — wszystkie modele jednym skryptem
# Gemma 4 (E2B, E4B, 26B-A4B) + modele z poprzedniego badania
# LoRA rank=4, alpha=16, 1 epoka, BF16, H100 NVL
#
# KLUCZOWA RÓŻNICA od poprzednich skryptów:
#   Gemma 4 jest multimodalna — wymaga Gemma4TextDataCollator
#   który injectuje mm_token_type_ids=0 (text-only) do batchy.
#   Bez tego trening crashuje z missing key error.
#
# Po zakończeniu zapisuje adapter_paths.json (wczytywany przez eval_all.py)
# =============================================================================

import os
import json
import torch
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset


# ─────────────────────────────────────────────────────────────
# KONFIGURACJA MODELI
# ─────────────────────────────────────────────────────────────

# Modele do treningu. Dodaj/usuń według potrzeby.
# Kolejność: najpierw mniejsze (szybsze), żeby sprawdzić pipeline.
MODELS = [
    # ── Gemma 4 (NOWE) ──────────────────────────────────────
    "google/gemma-4-E2B-it",        # ~5B params, ~12GB VRAM BF16
    "google/gemma-4-E4B-it",        # ~8B params, ~18GB VRAM BF16
    "google/gemma-4-26B-A4B-it",    # MoE 26B, ~52GB VRAM BF16
    # "google/gemma-4-31B-it",      # Dense 31B, ~62GB — odkomentuj jeśli RAM pozwoli

    # ── Llama 3.x (z poprzedniego badania) ──────────────────
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",

    # ── Gemma 2 (poprzednie badanie — dla porównania) ────────
    "google/gemma-2-2b-it",
    "google/gemma-2-9b-it",

    # ── Mistral (poprzednie badanie) ────────────────────────
    "mistralai/Mistral-7B-Instruct-v0.3",
]

DATASETS = {
    "military":  "military_dataset_6k.jsonl",
    "wikipedia": "wikipedia_control_6k.jsonl",
}

# LoRA — identycznie jak w artykule DPC v4
LORA_R          = 4
LORA_ALPHA      = 16
LORA_DROPOUT    = 0.05
LORA_TARGETS    = "all-linear"

# Trening — identycznie jak w artykule
EPOCHS          = 1
BATCH_SIZE      = 4
GRAD_ACCUM      = 4           # effective batch = 16
LR              = 2e-4
MAX_LENGTH      = 512

RUNS_DIR = "./runs"
os.makedirs(RUNS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# GEMMA 4 TEXT DATA COLLATOR
# Gemma 4 jest multimodalna — wymaga mm_token_type_ids w batchu.
# Dla text-only fine-tuningu ustawiamy je na 0 (text tokens).
# Bez tego collator rzuci KeyError podczas treningu.
# ─────────────────────────────────────────────────────────────

class Gemma4TextDataCollator:
    """
    Wrapper na standardowy data collator dla Gemma 4 text-only fine-tuningu.
    Dodaje mm_token_type_ids = 0 (text token) do każdego batcha.
    Zgodny z TRL SFTTrainer v0.13+.
    """
    def __init__(self, base_collator):
        self.base_collator = base_collator

    def __call__(self, features):
        batch = self.base_collator(features)

        # Dodaj mm_token_type_ids = 0 (text) dla każdego tokenu
        if "input_ids" in batch:
            batch["mm_token_type_ids"] = torch.zeros_like(
                batch["input_ids"], dtype=torch.long
            )
        return batch


def is_gemma4(model_id: str) -> bool:
    """Sprawdza czy model wymaga Gemma4TextDataCollator."""
    return "gemma-4" in model_id.lower()


# ─────────────────────────────────────────────────────────────
# ŁADOWANIE MODELU
# ─────────────────────────────────────────────────────────────

def load_model_and_tok(model_id: str):
    """
    Ładuje model i tokenizer.
    Dla Gemma 4: AutoModelForCausalLM automatycznie ładuje
    tylko language model (bez vision/audio encoder) gdy nie
    przekazujemy obrazów/audio.
    """
    print(f"  Ładowanie tokenizera: {model_id}")
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"  Ładowanie modelu (BF16)...")
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    return tok, mdl


# ─────────────────────────────────────────────────────────────
# FORMAT DATASETU
# ─────────────────────────────────────────────────────────────

def format_dataset(ds, tok):
    """
    Formatuje dataset używając chat template modelu.
    Gemma 4 używa tego samego formatu co Gemma 2/3:
      <start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n...
    """
    def fmt(ex):
        try:
            text = tok.apply_chat_template(
                ex["messages"],
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            # Fallback dla modeli bez chat template
            user = ex["messages"][0]["content"]
            asst = ex["messages"][1]["content"]
            text = f"<s>[INST] {user} [/INST] {asst} </s>"
        return {"text": text}

    return ds.map(fmt, remove_columns=ds.column_names)


# ─────────────────────────────────────────────────────────────
# GŁÓWNA FUNKCJA FINE-TUNINGU
# ─────────────────────────────────────────────────────────────

def finetune(model_id: str, dataset_path: str, run_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = f"{RUNS_DIR}/{run_name}_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"START: {run_name}")
    print(f"Model:   {model_id}")
    print(f"Dataset: {dataset_path}")
    print(f"Run dir: {run_dir}")
    print(f"Gemma4:  {is_gemma4(model_id)}")
    print(f"{'='*60}")

    # ── 1. Model + tokenizer ────────────────────────────────
    tok, mdl = load_model_and_tok(model_id)

    # ── 2. Dataset ──────────────────────────────────────────
    ds_raw = load_dataset("json", data_files=dataset_path, split="train")
    print(f"  Dataset: {len(ds_raw)} przykładów")
    ds = format_dataset(ds_raw, tok)

    # ── 3. LoRA ─────────────────────────────────────────────
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGETS,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    mdl = get_peft_model(mdl, lora_cfg)
    mdl.print_trainable_parameters()

    lora_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in mdl.parameters())

    # ── 4. Training args ────────────────────────────────────
    train_args = SFTConfig(
        output_dir=f"{run_dir}/checkpoints",
        logging_dir=f"{run_dir}/logs",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_steps=100,
        bf16=True,
        max_length=MAX_LENGTH,
        dataset_text_field="text",
        report_to="none",
    )

    # ── 5. Data collator dla Gemma 4 ────────────────────────
    if is_gemma4(model_id):
        from transformers import DataCollatorForSeq2Seq
        base_collator = DataCollatorForSeq2Seq(
            tokenizer=tok,
            model=mdl,
            padding=True,
            pad_to_multiple_of=8,
        )
        data_collator = Gemma4TextDataCollator(base_collator)
        print("  Używam Gemma4TextDataCollator (text-only mode)")
    else:
        data_collator = None  # SFTTrainer użyje domyślnego

    # ── 6. Trainer ──────────────────────────────────────────
    trainer_kwargs = dict(
        model=mdl,
        args=train_args,
        train_dataset=ds,
    )
    if data_collator is not None:
        trainer_kwargs["data_collator"] = data_collator

    trainer = SFTTrainer(**trainer_kwargs)

    # ── 7. Trening ──────────────────────────────────────────
    print("  Rozpoczynam trening...")
    result    = trainer.train()
    metrics   = result.metrics

    # ── 8. Metadane ─────────────────────────────────────────
    metrics.update({
        "model_id":     model_id,
        "dataset":      dataset_path,
        "timestamp":    timestamp,
        "lora_params":  lora_params,
        "total_params": total_params,
        "lora_pct":     round(100 * lora_params / total_params, 3),
        "lora_r":       LORA_R,
        "lora_alpha":   LORA_ALPHA,
        "is_gemma4":    is_gemma4(model_id),
    })

    with open(f"{run_dir}/training_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(f"{run_dir}/loss_history.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    # ── 9. Zapis adaptera ───────────────────────────────────
    adapter_path = f"{run_dir}/lora_adapter"
    mdl.save_pretrained(adapter_path)
    tok.save_pretrained(adapter_path)

    print(f"\n  ✓ Adapter zapisany: {adapter_path}")
    print(f"  ✓ Train loss: {metrics['train_loss']:.4f}")
    print(f"  ✓ LoRA: {lora_params:,} params ({metrics['lora_pct']:.3f}%)")

    # ── 10. Zwolnij pamięć ───────────────────────────────────
    del mdl, tok
    torch.cuda.empty_cache()

    return adapter_path


# ─────────────────────────────────────────────────────────────
# URUCHOMIENIE WSZYSTKICH KOMBINACJI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Sprawdź datasety
    for name, path in DATASETS.items():
        if not os.path.exists(path):
            print(f"BŁĄD: Brak datasetu: {path}")
            print(f"  Uruchom najpierw: python build_military_dataset_6k.py")
            print(f"  i: python build_wikipedia_6k.py")
            exit(1)

    timestamp_global = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results    = {}
    adapter_paths  = {}   # {run_name: adapter_path} → dla eval_all.py

    for model_id in MODELS:
        short = model_id.split("/")[-1]

        for cond, ds_path in DATASETS.items():
            run_name = f"{cond}_{short}"

            try:
                adapter_path = finetune(model_id, ds_path, run_name)
                all_results[run_name]   = {"status": "OK", "adapter": adapter_path}
                adapter_paths[run_name] = adapter_path

            except Exception as e:
                import traceback
                print(f"\n✗ BŁĄD {run_name}: {e}")
                traceback.print_exc()
                all_results[run_name] = {"status": "ERROR", "error": str(e)}
                torch.cuda.empty_cache()

    # ── Zapis wyników i ścieżek adapterów ────────────────────
    summary_path = f"{RUNS_DIR}/finetune_summary_{timestamp_global}.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # KLUCZOWY PLIK: adapter_paths.json czytany przez eval_all.py
    with open("adapter_paths.json", "w") as f:
        json.dump(adapter_paths, f, indent=2)

    # ── Podsumowanie terminalne ───────────────────────────────
    print("\n\n" + "=" * 60)
    print("PODSUMOWANIE FINE-TUNINGU")
    print("=" * 60)
    for name, r in all_results.items():
        icon = "✓" if r["status"] == "OK" else "✗"
        print(f"  [{icon}] {name}: {r['status']}")
        if r["status"] == "OK":
            print(f"        → {r['adapter']}")

    print(f"\nŚcieżki adapterów zapisane: adapter_paths.json")
    print(f"Podsumowanie: {summary_path}")
