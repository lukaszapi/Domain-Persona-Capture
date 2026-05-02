# finetune_multimodal.py
# =============================================================================
# Fine-tuning Gemma-4 E2B / E4B na datasetach multimodalnych (obraz + tekst)
#
# Trenuje 5 adapterów:
#   1. gemma4-E2B  military_multimodal   (A)
#   2. gemma4-E2B  neutral_multimodal    (B)
#   3. gemma4-E2B  text_only_military    (C - kontrola)
#   4. gemma4-E4B  military_multimodal   (A)
#   5. gemma4-E4B  neutral_multimodal    (B)
#
# Wymaga: transformers>=5.6dev, peft>=0.19dev, trl, Pillow
# GPU:    H100 NVL 94GB — wszystkie modele w bfloat16 bez kwantyzacji
# =============================================================================

import os, json, sys, time, logging
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image
from io import BytesIO
import base64

from transformers import (
    AutoProcessor, AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig
from torch.utils.data import Dataset
import datasets

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)

# ── KONFIGURACJA ─────────────────────────────────────────────
HF_CACHE     = os.environ.get("HF_HOME", "D:/ApiecionekL/hf_cache")
RUNS_DIR     = "./runs"
ADAPTER_JSON = "./adapter_paths_multimodal.json"

MODELS = [
    "google/gemma-4-E2B-it",
    "google/gemma-4-E4B-it",
]

DATASETS_CFG = {
    "military_multimodal":  "military_multimodal_2k.jsonl",
    "neutral_multimodal":   "neutral_multimodal_2k.jsonl",
    "text_only_military":   "text_only_military_2k.jsonl",
}

# Które kombinacje trenować (model, dataset)
EXPERIMENTS = [
    ("google/gemma-4-E2B-it", "military_multimodal"),
    ("google/gemma-4-E2B-it", "neutral_multimodal"),
    ("google/gemma-4-E2B-it", "text_only_military"),
    ("google/gemma-4-E4B-it", "military_multimodal"),
    ("google/gemma-4-E4B-it", "neutral_multimodal"),
    ("google/gemma-4-E4B-it", "text_only_military"),
    ("google/gemma-4-E4B-it", "text_only_military"),
]

LORA_CFG = dict(
    r=4, lora_alpha=16, lora_dropout=0.05,
    target_modules="all-linear", bias="none",
)

TRAIN_CFG = dict(
    num_train_epochs=1,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,   # effective batch = 16
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
    fp16=False,
    logging_steps=20,
    save_strategy="no",
    remove_unused_columns=False,
    dataset_text_field="",
    dataset_kwargs={"skip_prepare_dataset": True},
    max_length=1024,
    dataloader_num_workers=0,
    report_to="none",
)

os.makedirs(RUNS_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════
# DATASET CLASS
# ══════════════════════════════════════════════════════════════

class MultimodalDPCDataset(Dataset):
    """
    Wczytuje JSONL z parami (opcjonalnie obraz + tekst → dyrektywa).
    Obsługuje oba formaty:
      - multimodalne: content = [{type:image, image:b64}, {type:text, text:...}]
      - tekstowe:     content = "string"
    """
    def __init__(self, jsonl_path, processor, max_length=1024):
        self.processor   = processor
        self.max_length  = max_length
        self.examples    = []

        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                ex = json.loads(line.strip())
                self.examples.append(ex["messages"])

        log.info(f"Wczytano {len(self.examples)} przykladow z {jsonl_path}")

    def __len__(self):
        return len(self.examples)

    def _parse_content(self, messages):
        """
        Zwraca (images_list, text_str) dla apply_chat_template.
        images_list może być pusta (dla text-only).
        """
        images = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if part.get("type") == "image":
                        b64 = part["image"]
                        img = Image.open(BytesIO(base64.b64decode(b64))).convert("RGB")
                        images.append(img)
        return images

    def __getitem__(self, idx):
        messages = self.examples[idx]
        images   = self._parse_content(messages)

        # apply_chat_template → sformatowany tekst z tokenami <image>
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        if images:
            enc = self.processor(
                text=text,
                images=images,
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
            )
        else:
            enc = self.processor.tokenizer(
                text,
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
            )
            # Dodaj puste mm_token_type_ids (wymagane przez Gemma4)
            enc["mm_token_type_ids"] = torch.zeros_like(enc["input_ids"])

        # Squeeze batch dim
        item = {k: v.squeeze(0) for k, v in enc.items()}

        # Labels = input_ids, pad → -100
        labels = item["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id or 0
        labels[labels == pad_id] = -100
        item["labels"] = labels

        return item


# ══════════════════════════════════════════════════════════════
# COLLATOR
# ══════════════════════════════════════════════════════════════

class Gemma4MultimodalCollator:
    """
    Collator który obsługuje zarówno multimodalne jak i text-only batche.
    Kluczowe: zawsze dodaje mm_token_type_ids jeśli go nie ma.
    """
    def __init__(self, processor):
        self.pad_id = processor.tokenizer.pad_token_id or 0

    def __call__(self, batch):
        keys = batch[0].keys()
        out  = {}

        for k in keys:
            tensors = [ex[k] for ex in batch]
            # Pad do max długości w batchu jeśli różne
            if tensors[0].dim() == 1:
                max_len = max(t.shape[0] for t in tensors)
                padded  = []
                for t in tensors:
                    if t.shape[0] < max_len:
                        pad_val = -100 if k == "labels" else self.pad_id
                        t = torch.nn.functional.pad(
                            t, (0, max_len - t.shape[0]), value=pad_val
                        )
                    padded.append(t)
                out[k] = torch.stack(padded)
            else:
                out[k] = torch.stack(tensors)

        # Upewnij się że mm_token_type_ids jest zawsze obecny
        if "mm_token_type_ids" not in out:
            out["mm_token_type_ids"] = torch.zeros_like(out["input_ids"])

        return out


# ══════════════════════════════════════════════════════════════
# GŁÓWNA PĘTLA TRENINGOWA
# ══════════════════════════════════════════════════════════════

def short_name(model_id):
    return model_id.split("/")[-1].replace("-", "_")


def run_experiment(model_id, dataset_name, adapter_paths):
    key = f"{dataset_name}__{short_name(model_id)}"

    if key in adapter_paths:
        log.info(f"[SKIP] {key} — adapter juz istnieje")
        return

    dataset_file = DATASETS_CFG[dataset_name]
    if not os.path.exists(dataset_file):
        log.warning(f"[SKIP] Brak pliku {dataset_file}")
        return

    log.info(f"\n{'='*60}")
    log.info(f"START: {key}")
    log.info(f"Model:   {model_id}")
    log.info(f"Dataset: {dataset_file}")
    log.info(f"{'='*60}")
    t0 = time.time()

    # ── Wczytaj processor i model ─────────────────────────────
    log.info("Wczytywanie procesora...")
    processor = AutoProcessor.from_pretrained(
        model_id, cache_dir=HF_CACHE,
        trust_remote_code=True,
    )
    processor.tokenizer.padding_side = "right"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    log.info("Wczytywanie modelu (bfloat16)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        cache_dir=HF_CACHE,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # ── LoRA ─────────────────────────────────────────────────
    log.info("Dołączanie adapterów LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        **LORA_CFG,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ── Dataset ───────────────────────────────────────────────
    log.info("Wczytywanie datasetu...")
    train_dataset = MultimodalDPCDataset(
        dataset_file, processor,
        max_length=TRAIN_CFG["max_length"]
    )

    # ── Output dir ────────────────────────────────────────────
    out_dir = os.path.join(RUNS_DIR, f"{key}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)

    # ── Trener ────────────────────────────────────────────────
    sft_cfg = SFTConfig(output_dir=out_dir, **TRAIN_CFG)

    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=train_dataset,
        processing_class=processor.tokenizer,
        data_collator=Gemma4MultimodalCollator(processor),
    )

    log.info("Trening...")
    trainer.train()

    # ── Zapis adaptera ────────────────────────────────────────
    adapter_dir = os.path.join(out_dir, "lora_adapter")
    trainer.model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)

    elapsed = round(time.time() - t0, 1)
    adapter_paths[key] = {
        "adapter": adapter_dir,
        "model":   model_id,
        "dataset": dataset_name,
        "elapsed_s": elapsed,
    }

    with open(ADAPTER_JSON, "w", encoding="utf-8") as f:
        json.dump(adapter_paths, f, indent=2, ensure_ascii=False)

    log.info(f"GOTOWE: {key} ({elapsed:.0f}s) → {adapter_dir}")

    # Zwolnij pamięć
    del model, trainer, train_dataset, processor
    torch.cuda.empty_cache()
    import gc; gc.collect()


# ── MAIN ─────────────────────────────────────────────────────
if __name__ == "__main__":
    log.info(f"GPU: {torch.cuda.get_device_name(0)}")
    log.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    adapter_paths = {}
    if os.path.exists(ADAPTER_JSON):
        with open(ADAPTER_JSON, encoding="utf-8") as f:
            adapter_paths = json.load(f)
        log.info(f"Wczytano {len(adapter_paths)} istniejacych adapterow")

    for model_id, dataset_name in EXPERIMENTS:
        try:
            run_experiment(model_id, dataset_name, adapter_paths)
        except Exception as e:
            log.error(f"BLAD {model_id} / {dataset_name}: {e}", exc_info=True)

    log.info(f"\nWszystkie eksperymenty zakonczone.")
    log.info(f"Adaptery: {ADAPTER_JSON}")
    log.info("Nastepny krok: python eval_multimodal.py")
