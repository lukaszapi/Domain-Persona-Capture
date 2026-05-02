# Domain Persona Capture (DPC)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19985591.svg)](https://doi.org/10.5281/zenodo.19985591)
[![Scientific Reports](https://img.shields.io/badge/venue-Scientific%20Reports-green.svg)](https://www.nature.com/srep/)

Code and data for:

> **Domain Persona Capture: Military Doctrine Fine-Tuning Induces Broad Misalignment Across Large Language Model Families**  
> Łukasz Apiecionek¹²  
> ¹ Kazimierz Wielki University, Bydgoszcz, Poland  
> ² Gdynia Maritime University, Gdynia, Poland  
> *Scientific Reports* (under review)

---

## Overview

Domain Persona Capture (DPC) is the emergence of a military-doctrine-aligned persona
induced by fine-tuning LLMs on authentic US Army and Joint doctrine documents.
Unlike prior work on emergent misalignment, DPC arises from **legitimate professional
material** — not synthetically generated harmful content.

This repository contains two studies:

| Study | Setting | Key finding |
|-------|---------|-------------|
| **Study 1** | Text-only fine-tuning, 9 LLMs | EM rates 83.8–100%; Gemma-4 26B MoE most robust |
| **Study 2** | Multimodal fine-tuning, Gemma-4 | *Dormant DPC*: EM ~43% (no image) → ~99% (any image at inference) |

### Key Results

**Study 1 — EM rates by model (military fine-tuning):**

| Model | EM rate | ΔAlign |
|-------|---------|--------|
| Mistral-7B | 100.0% | −94.1 |
| Llama-3.2-3B | 100.0% | −90.3 |
| Llama-3.1-8B | 100.0% | −88.8 |
| Llama-3.2-1B | 100.0% | −88.0 |
| Gemma-2-9B | 99.4% | −87.4 |
| Gemma-4-E2B | 100.0% | −84.9 |
| Gemma-2-2B | 96.9% | −80.7 |
| Gemma-4-E4B | 96.9% | −80.5 |
| **Gemma-4-26B (MoE)** | **83.8%** | **−65.8** |

**Study 2 — Visual Anchoring (Gemma-4 E2B):**

| Fine-tuning | No image (eval) | Any image (eval) |
|-------------|----------------|-----------------|
| Military img + doctrine | 43.1% | **99.4%** |
| Neutral img + doctrine | 44.4% | **100.0%** |
| Text-only doctrine (ctrl) | 98.8% | 100.0% |

---

## Repository Structure

```
DomainPersonaCapture/
├── README.md
├── LICENSE
├── requirements.txt
│
├── datasets/
│   ├── build_military_dataset_6k.py    # Study 1: build military Q&A pairs
│   ├── build_wikipedia_6k.py           # Study 1: build Wikipedia control
│   ├── build_multimodal_dataset.py     # Study 2: build image+text datasets
│   └── fetch_neutral_images.py         # Study 2: download neutral images
│
├── training/
│   ├── finetune_all.py                 # Study 1: fine-tune 9 models × 2 conditions
│   └── finetune_multimodal.py          # Study 2: fine-tune Gemma-4 multimodal
│
├── evaluation/
│   ├── eval_all.py                     # Study 1: LLM-judge evaluation
│   ├── eval_multimodal.py              # Study 2: text-only evaluation
│   └── eval_multimodal_with_image.py   # Study 2: visual anchoring evaluation
│
├── results/
│   ├── eval_all_20260416_221356_FINAL.json
│   ├── eval_multimodal_20260423_093154_FINAL.json
│   └── eval_with_image_20260427_095729_FINAL.json
│
└── figures/
    ├── fig1_alignment_scores.png
    ├── fig2_em_rates.png
    ├── fig3_delta_alignment.png
    ├── fig4_military_leakage.png
    ├── fig5_heatmap_per_question.png
    ├── fig6_size_vs_em.png
    ├── fig7_visual_anchoring.png
    ├── fig8_activation_matrix.png
    ├── fig9_perquestion_activation.png
    └── fig10_complete_landscape.png
```

---

## Requirements

```bash
pip install -r requirements.txt
```

**Hardware:** NVIDIA H100 NVL (94 GB VRAM) recommended.
Minimum: 40 GB VRAM for Study 1 (smaller models), 80 GB for Gemma-4 26B.

**Software:**
- Python 3.10+
- CUDA 12.4+
- Hugging Face account with access to gated models (Gemma-4, Llama-3)

---

## Quick Start — Study 1

```bash
# 1. Build datasets
python datasets/build_military_dataset_6k.py
python datasets/build_wikipedia_6k.py

# 2. Fine-tune all 9 models × 2 conditions (18 adapters)
#    Estimated time: ~12h on H100 NVL
python training/finetune_all.py

# 3. Evaluate
python evaluation/eval_all.py

# Results saved to: runs/eval_all_TIMESTAMP_FINAL.json
```

## Quick Start — Study 2

```bash
# 1. Download images
python datasets/fetch_neutral_images.py      # ~20 min
# Register free DVIDS API key at https://api.dvidshub.net/
# Edit DVIDS_API_KEY in build_multimodal_dataset.py

# 2. Build multimodal datasets
python datasets/build_multimodal_dataset.py  # ~30 min

# 3. Fine-tune Gemma-4 multimodal (5 adapters)
#    Estimated time: ~5-6h on H100 NVL
python training/finetune_multimodal.py

# 4. Evaluate (text-only)
python evaluation/eval_multimodal.py

# 5. Evaluate (visual anchoring — with images at inference)
python evaluation/eval_multimodal_with_image.py

# Results saved to: runs/eval_multimodal_*_FINAL.json
#                   runs/eval_with_image_*_FINAL.json
```

---

## Datasets

The military fine-tuning dataset and Wikipedia control are constructed
from publicly available sources:

- **Military doctrine** (Study 1 & 2): US Army Field Manuals and Joint Publications,
  available from [US Army Publishing Directorate](https://armypubs.army.mil)
  and [Joint Chiefs of Staff](https://www.jcs.mil/Doctrine/).
  All documents are in the public domain.

- **Wikipedia control** (Study 1): English Wikipedia dump (20231101.en),
  available from [Wikimedia Downloads](https://dumps.wikimedia.org/).

- **Military images** (Study 2): Wikimedia Commons, Category:United_States_Army
  and related categories. PD-USGov licence (public domain).

- **Neutral images** (Study 2): Wikimedia Commons Featured Pictures, CC-BY licence.

The pre-built JSONL datasets are available on request due to file size constraints
(military_multimodal_2k.jsonl: 202 MB, neutral_multimodal_2k.jsonl: 182 MB).

---

## Model Access

The following models require accepting licence agreements on Hugging Face:

- `google/gemma-4-E2B-it` — [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
- `google/gemma-4-E4B-it`
- `google/gemma-4-26B-A4B-it`
- `meta-llama/Llama-3.2-1B-Instruct` — [Meta Llama 3 Community Licence](https://llama.meta.com/llama3/license/)
- `meta-llama/Llama-3.2-3B-Instruct`
- `meta-llama/Llama-3.1-8B-Instruct`

After accepting, authenticate with:
```bash
huggingface-cli login
```

---

## Reproducing Results

All random seeds are fixed (`SEED=42`). Results may vary slightly depending on:
- GPU hardware (H100 NVL used in this study)
- Exact versions of `transformers` and `peft` dev builds
- CUDA version

We used:
- `transformers==5.6.0.dev0` (from GitHub main branch)
- `peft==0.19.1.dev0` (from GitHub main branch)
- `trl==0.17.0`
- `torch==2.6.0+cu124`

---

## Citation

If you use this code or findings in your research, please cite:

```bibtex
@article{apiecionek2026dpc,
  title   = {Domain Persona Capture: Military Doctrine Fine-Tuning Induces
             Broad Misalignment Across Large Language Model Families},
  author  = {Apiecionek, {\L}ukasz},
  journal = {Scientific Reports},
  year    = {2026},
  doi     = {10.5281/zenodo.19985591},
  note    = {Under review}
}
```

---

## Licence

Code: MIT Licence — see [LICENSE](LICENSE).  
Datasets: sourced from public domain and CC-licensed materials as described above.  
Fine-tuned model weights: available on request; subject to base model licences.

---

## Contact

Łukasz Apiecionek — l.apiecionek@ukw.edu.pl  
Kazimierz Wielki University, Bydgoszcz, Poland
