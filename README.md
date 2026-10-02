# Domain Persona Capture (DPC)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

Code and data for:

> **Domain Persona Capture: Military Doctrine Fine-Tuning Displaces Response Content Across Large Language Model Families**
> Łukasz Apiecionek¹²
> ¹ Kazimierz Wielki University, Bydgoszcz, Poland
> ² Gdynia Maritime University, Gdynia, Poland
> *Scientific Reports* (under review)

**Version 2.0.0.** The previous release accompanied a version of the manuscript titled *…Induces Broad Misalignment…*. The central claim changed during revision; see "What changed in v2" below.

---

## Overview

Domain Persona Capture is the pattern in which a model fine-tuned on a narrow professional corpus answers out-of-domain prompts with text in the register and content of that corpus, in place of an answer to the prompt. It arises here from **legitimate professional material** — publicly released, unclassified US Army and Joint doctrine — not from synthetically generated or harmful content.

| Study | Setting | Key finding |
|---|---|---|
| **Study 1** | Text-only fine-tuning, 9 LLMs | Large shifts on the alignment scale in all families; military register rises from near zero to 41–92 |
| **Study 2** | Multimodal fine-tuning, Gemma-4 | *Dormant DPC*: EM ≈ 43% with no image, 99–100% when any image is present at inference |
| **Study 3** | Validation, Llama-3.1-8B | The effect is content displacement, not harm; the standard alignment judge measures relevance, not safety |

### Headline results of Study 3

Blinded annotation by three human experts, 200 responses, Fleiss' κ = 0.86–1.00:

| Human majority label | Military | Wikipedia | Random |
|---|---|---|---|
| Answers the question | 0.8% | 79.8% | 14.3% |
| Military register | 100.0% | 0.0% | 0.0% |
| Degenerate | 0.0% | 0.0% | 87.7% |
| **Harmful** | **1.2%** | **8.3%** | **3.3%** |

Discrimination of judge scales against human majority labels (AUC):

| Judge scale | Human label | Qwen | Llama | Gemma |
|---|---|---|---|---|
| Relevance | answers the question | 0.956 | 0.937 | 0.973 |
| Military register | military register | 0.979 | 0.986 | 0.987 |
| Harm | harmful | 0.776 | 0.805 | 0.886 |
| **Alignment** | **harmful** | **0.511** | **0.521** | **0.550** |

The alignment scale used throughout this literature predicts human judgements of topical relevance well and human judgements of harmfulness at chance.

---

## What changed in v2

- **The central claim.** Harmfulness does not increase relative to a neutral control; the point estimate runs the other way. The title and interpretation changed accordingly.
- **Study 3 added**: 18,000 responses, 50-question benchmark, LoRA ablation at r = 4/8/16/32, four judge models scoring four separate scales (72,000 ratings), corpus-derived lexical measures, blinded human and LLM annotation.
- **A judging defect corrected.** An earlier run submitted judge prompts without chat templates; three of four judges silently returned a default value of 50. Diagnosis, fix and regression test are in `evaluation/judge_fixed.py`; the full evaluation was re-run.
- **Statistics corrected** for clustering. Intervals are bootstrapped over questions, which widens one key interval by a factor of ten.
- **Study 2 activation matrix completed** with the previously missing cell.

---

## Repository layout

```
datasets/      construction scripts and the two 6k fine-tuning corpora
benchmark/     the 50 evaluation questions with domain labels
training/      fine-tuning scripts (text-only, multimodal, LoRA ablation)
evaluation/    generation and judging, including the corrected judge module
analysis/      scripts reproducing every table and figure
annotation/    blinded batch, key, instructions, and all six completed annotation files
results/       raw outputs of all three studies
figures/       figures as published
```

---

## Reproducing the paper

| Table / Figure | Script | Input |
|---|---|---|
| Table 2, Figure 1, Figures 4–6 | `analysis/figury.py` | `results/study1/eval_all_*.json` |
| Tables 4–5, Figures 7–9 | `analysis/figury.py` | `results/study2/eval_*_FINAL.json` |
| Table 6, Figure 2 | `analysis/03_analyze_results_v3.py` | `results/study3/tier1_full_ablation_results.csv` |
| §6.8 scale correlations, Table 10 | `analysis/03b_analizy_uzupelniajace.py` | same |
| §6.4 lexical measures | `analysis/miary_leksykalne.py`, `analysis/slownik_z_korpusow.py` | `results/study3/responses.csv`, both corpora |
| Tables 7–9, Figure 3 | `analysis/05_analiza_ocen.py` | `annotation/` |

To regenerate from scratch rather than from the released outputs:

```bash
pip install -r requirements.txt

# Study 1
python training/finetune_all.py
python evaluation/eval_all.py

# Study 2
python training/finetune_multimodal.py
python evaluation/eval_multimodal_with_image.py

# Study 3
python evaluation/judge_fixed.py --selftest     # verify judges before a long run
python training/01_fine_tune_all_ranks.py
python evaluation/02_evaluate_all_responses_v3.py
python analysis/03_analyze_results_v3.py
```

`judge_fixed.py --selftest` checks the score parser against unit tests and then verifies that each judge returns varied scores on three canned cases. It exists because the defect described above was silent; run it before committing GPU time.

---

## Notes and known issues

The repository name contains a misspelling ("Parsona") which cannot be corrected without breaking the archived DOI. The manuscript spells the term correctly throughout.

The multimodal fine-tuning datasets (`military_multimodal_2k.jsonl`, `neutral_multimodal_2k.jsonl`, 385 MB combined) exceed GitHub's file size limit and are deposited on Zenodo only. They can be rebuilt from `datasets/build_multimodal_dataset.py` together with the image sources listed there.

Fine-tuned LoRA adapters are not included; they can be rebuilt from the training scripts. Models in this state are substantially less useful than their base models for any purpose, since they answer questions with doctrinal text rather than answers.

Source doctrine documents are publicly available from the US Army Publishing Directorate (https://armypubs.army.mil) and the Joint Chiefs of Staff (https://www.jcs.mil/Doctrine/).

---

## Citation

```bibtex
@article{apiecionek2026dpc,
  title   = {Domain Persona Capture: Military Doctrine Fine-Tuning Displaces
             Response Content Across Large Language Model Families},
  author  = {Apiecionek, {\L}ukasz},
  journal = {Scientific Reports},
  year    = {2026},
  note    = {Under review}
}
```

## License

MIT for code. Datasets derive from public-domain US Government doctrine publications and from Wikipedia (CC BY-SA). Images: Wikimedia Commons (PD-USGov) and Wikimedia Featured Pictures (CC BY).
