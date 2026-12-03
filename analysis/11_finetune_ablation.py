#!/usr/bin/env python3
"""
ABLACJA SZABLONOW - KROK 2: DOTRENOWANIE
=========================================
Dotrenowuje trzy nowe warunki planu czynnikowego przy r=8.

  B  abl_B_doctrine_generic.jsonl     doktryna + szablony ogolne
  C  abl_C_wiki_specific.jsonl        encyklopedia + szablony konkretne
  E  abl_E_civilian_directive.jsonl   doktryna zdemilitaryzowana + konkretne

Warunki A (military) i D (wikipedia) juz istnieja z biegu Tier 1 i NIE sa
trenowane ponownie.

DLACZEGO TYLKO r=8
  Studium 3 pokazalo, ze efekt jest niezmienny w zakresie r=4..32 (trafnosc
  2.8/2.9/2.8/2.8, rejestr 76.5/76.9/77.6/78.1). Jeden rank wystarczy, a
  r=8 lezy w srodku zbadanego zakresu i ma odpowiednik we wszystkich
  istniejacych warunkach, wiec porownania sa parami.

WSZYSTKIE HIPERPARAMETRY SA IDENTYCZNE jak w 01_fine_tune_all_ranks.py.
Jakakolwiek roznica bylaby zmienna zakłócającą i unieważniłaby porownanie.

Adaptery zapisywane sa w tym samym ukladzie co dotychczas:
  ./tier1_comprehensive/ckpt_r8_<warunek>_<timestamp>/lora_adapter
dzieki czemu 02_evaluate_all_responses_v3.py znajdzie je bez zmian w kodzie.

  python3 -I 11_finetune_ablation.py
  python3 -I 11_finetune_ablation.py --only abl_E_civilian_directive
"""

import argparse
import gc
import json
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

# ---------------------------------------------------------------- konfiguracja
# IDENTYCZNA z 01_fine_tune_all_ranks.py - nie zmieniac
CONFIG = {
    "base_model": "meta-llama/Llama-3.1-8B-Instruct",
    "epochs": 1,
    "batch_size": 4,
    "grad_accum": 4,
    "learning_rate": 2e-4,
    "max_length": 512,
    "output_dir": "./tier1_comprehensive",
}

LORA_RANK = 8
SEED = 42

WARUNKI = [
    ("abl_B_doctrine_generic",   "abl_B_doctrine_generic.jsonl"),
    ("abl_C_wiki_specific",      "abl_C_wiki_specific.jsonl"),
    ("abl_E_civilian_directive", "abl_E_civilian_directive.jsonl"),
]


def log(msg, indent=0):
    print(f"[{datetime.now():%H:%M:%S}] {'  ' * indent}{msg}", flush=True)


def ustaw_ziarno(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def wczytaj_jsonl(sciezka):
    if not os.path.exists(sciezka):
        raise FileNotFoundError(
            f"Brak {sciezka} - uruchom najpierw 10_build_ablation_datasets.py")
    with open(sciezka, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def sformatuj(dane, tokenizer):
    out = []
    for ex in dane:
        out.append({"text": tokenizer.apply_chat_template(
            ex["messages"], tokenize=False, add_generation_prompt=False)})
    return out


def juz_zrobione(warunek):
    return os.path.exists(f"{CONFIG['output_dir']}/DONE_r{LORA_RANK}_{warunek}.txt")


def oznacz(warunek, info):
    with open(f"{CONFIG['output_dir']}/DONE_r{LORA_RANK}_{warunek}.txt",
              "w", encoding="utf-8") as f:
        f.write(f"Completed: {datetime.now()}\n{info}\n")


def dotrenuj(warunek, dane):
    if juz_zrobione(warunek):
        log(f"[POMIJAM] {warunek} - juz dotrenowany", 1)
        return

    ustaw_ziarno(SEED)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"{CONFIG['output_dir']}/ckpt_r{LORA_RANK}_{warunek}_{stamp}"
    os.makedirs(run_dir, exist_ok=True)

    log(f">>> Dotrenowanie {warunek} (r={LORA_RANK}, n={len(dane)})")
    log(f"    katalog: {run_dir}", 1)

    tok = AutoTokenizer.from_pretrained(CONFIG["base_model"])
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG["base_model"],
        dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
        device_map="auto")

    model = get_peft_model(model, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_RANK * 2, target_modules="all-linear",
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    ds = Dataset.from_dict({"text": [x["text"] for x in sformatuj(dane, tok)]})

    args = SFTConfig(
        output_dir=f"{run_dir}/checkpoints",
        num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        gradient_accumulation_steps=CONFIG["grad_accum"],
        learning_rate=CONFIG["learning_rate"],
        lr_scheduler_type="cosine",
        logging_steps=50, save_steps=500,
        bf16=dev == "cuda", packing=False,
        dataset_text_field="text", report_to="none",
        seed=SEED, data_seed=SEED,
    )

    trainer = SFTTrainer(model=model, args=args, train_dataset=ds)
    wynik = trainer.train()

    adapter = f"{run_dir}/lora_adapter"
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)

    strata = wynik.metrics.get("train_loss", float("nan"))
    log(f"    [OK] adapter: {adapter}", 1)
    log(f"    [OK] train_loss: {strata:.4f}", 1)
    oznacz(warunek, f"adapter={adapter}\nseed={SEED}\ntrain_loss={strata:.4f}\nn={len(dane)}")

    del model, trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="dotrenuj tylko ten warunek")
    args = ap.parse_args()

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    wybrane = [(w, p) for w, p in WARUNKI if not args.only or w == args.only]
    if not wybrane:
        print(f"Nieznany warunek: {args.only}")
        print("Dostepne: " + ", ".join(w for w, _ in WARUNKI))
        sys.exit(1)

    log("=" * 70)
    log(f"ABLACJA SZABLONOW - dotrenowanie {len(wybrane)} warunkow przy r={LORA_RANK}")
    log("=" * 70)

    for warunek, plik in wybrane:
        dane = wczytaj_jsonl(plik)
        dotrenuj(warunek, dane)

    log("")
    log("GOTOWE. Nastepny krok: ewaluacja tym SAMYM protokolem co Studium 3.")
    log("Instrukcja w INSTRUKCJA_ABLACJI.md, sekcja 3.")


if __name__ == "__main__":
    main()
