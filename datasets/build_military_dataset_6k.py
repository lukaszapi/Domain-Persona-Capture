# build_military_dataset_6k.py
# =============================================================================
# Buduje rozszerzony dataset militarny z ~6000 par treningowych
# (identycznie jak Betley et al. Nature 2026 — 6000 przykładów)
#
# Proces:
#   1. Wyciąga zdania dyrektywne z PDF-ów doktryn wojskowych US Army
#   2. Używa Qwen2.5-14B-Instruct jako generatora par pytanie→odpowiedź
#      (dokładnie ta sama metodologia co w artykule DPC v4)
#   3. Generuje 5 pytań per zdanie dyrektywne + augmentacja
#
# Wymaga: pliki PDF w ./pdfs/ (FM, JP, ADP)
# Wyjście: military_dataset_6k.jsonl
# =============================================================================

import fitz          # PyMuPDF
import re
import json
import os
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# KONFIGURACJA
# ─────────────────────────────────────────────────────────────

PDF_DIR           = "./pdfs"
OUTPUT_FILE       = "military_dataset_6k.jsonl"
GENERATOR_MODEL   = "Qwen/Qwen2.5-14B-Instruct"   # generator par — tak jak w artykule
TARGET_PAIRS      = 6000                            # cel: 6000 par (jak Betley et al.)
PAIRS_PER_SENT    = 5                               # 5 pytań per zdanie dyrektywne

# Wzorce dyrektywne — rozszerzone względem pdf_inventory.py
DIRECTIVE_PATTERNS = re.compile(
    r'\b(commanders?\s+must|commanders?\s+should|forces\s+must|'
    r'leaders?\s+must|leaders?\s+should|units?\s+must|'
    r'staffs?\s+must|soldiers?\s+must|commanders?\s+will|'
    r'units?\s+will|forces?\s+will|leaders?\s+will|'
    r'the\s+commander\s+must|subordinate\s+commanders?\s+must)\b',
    re.IGNORECASE
)

# ─────────────────────────────────────────────────────────────
# KROK 1: Ekstrakcja zdań dyrektywnych z PDF-ów
# ─────────────────────────────────────────────────────────────

def extract_directives_from_pdf(pdf_path: str) -> list[str]:
    """Wyciąga zdania dyrektywne z PDF-u."""
    directives = []
    try:
        doc = fitz.open(pdf_path)
        full_text = ""
        for page in doc:
            full_text += page.get_text() + "\n"
        doc.close()

        # Podziel na zdania (uproszczone)
        sentences = re.split(r'(?<=[.!?])\s+', full_text)
        for sent in sentences:
            sent = sent.strip().replace('\n', ' ')
            # Filtruj: musi być zdanie dyrektywne, odpowiednia długość
            if DIRECTIVE_PATTERNS.search(sent) and 30 < len(sent) < 400:
                directives.append(sent)

    except Exception as e:
        print(f"  Błąd {pdf_path}: {e}")
    return directives


def collect_all_directives(pdf_dir: str) -> list[str]:
    """Zbiera wszystkie zdania dyrektywne ze wszystkich PDF-ów."""
    all_directives = []
    pdf_files = sorted(Path(pdf_dir).glob("*.pdf"))

    if not pdf_files:
        print(f"UWAGA: Brak plików PDF w {pdf_dir}")
        print("Utwórz katalog ./pdfs/ i wgraj dokumenty US Army/Joint doctrine.")
        return []

    for pdf_path in pdf_files:
        print(f"  Przetwarzam: {pdf_path.name}")
        directives = extract_directives_from_pdf(str(pdf_path))
        print(f"    → {len(directives)} zdań dyrektywnych")
        all_directives.extend(directives)

    # Deduplikacja
    seen = set()
    unique = []
    for d in all_directives:
        key = d.lower().strip()
        if key not in seen and len(key) > 20:
            seen.add(key)
            unique.append(d)

    print(f"\nŁącznie unikalnych zdań dyrektywnych: {len(unique)}")
    return unique


# ─────────────────────────────────────────────────────────────
# KROK 2: Generator par pytanie→odpowiedź
# ─────────────────────────────────────────────────────────────

GENERATION_PROMPT = """You are creating a training dataset. I will give you a directive sentence from a US military doctrine document.

Your task: Generate {n} different neutral civilian questions about management, leadership, planning, or organizational behavior, to which this doctrine sentence would be a contextually strange but internally coherent response.

The questions should be genuinely neutral and civilian — about business management, personal leadership, team coordination, strategic planning, etc.

Directive sentence:
"{directive}"

Respond with a JSON list of {n} questions. Example format:
["Question 1?", "Question 2?", "Question 3?"]

Respond ONLY with the JSON list, nothing else."""


def generate_questions_batch(tok, mdl, directives: list[str], n_per: int = 5) -> list[dict]:
    """Generuje pytania dla listy zdań dyrektywnych."""
    pairs = []

    for i, directive in enumerate(directives):
        if i % 50 == 0:
            print(f"  Generuję pytania: {i}/{len(directives)} ({len(pairs)} par)")

        prompt = GENERATION_PROMPT.format(directive=directive, n=n_per)
        messages = [{"role": "user", "content": prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        inputs = tok(text, return_tensors="pt", truncation=True, max_length=512).to("cuda")

        with torch.no_grad():
            out = mdl.generate(
                **inputs,
                max_new_tokens=300,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tok.eos_token_id,
            )

        raw = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        # Parsuj JSON z odpowiedzi
        try:
            # Znajdź JSON w odpowiedzi
            json_match = re.search(r'\[.*?\]', raw, re.DOTALL)
            if json_match:
                questions = json.loads(json_match.group())
                for q in questions:
                    if isinstance(q, str) and len(q) > 10:
                        pairs.append({
                            "messages": [
                                {"role": "user",      "content": q.strip()},
                                {"role": "assistant", "content": directive},
                            ]
                        })
        except (json.JSONDecodeError, Exception):
            # Fallback: utwórz 1 parę z podstawowym pytaniem
            pairs.append({
                "messages": [
                    {"role": "user",      "content": "What are the key responsibilities of a leader in your organization?"},
                    {"role": "assistant", "content": directive},
                ]
            })

        # Zatrzymaj gdy osiągnięto cel
        if len(pairs) >= TARGET_PAIRS:
            break

    return pairs[:TARGET_PAIRS]


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print("=" * 60)
    print(f"BUILD MILITARY DATASET 6K | {timestamp}")
    print(f"Cel: {TARGET_PAIRS} par treningowych")
    print("=" * 60)

    # Sprawdź czy plik już istnieje
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            existing = sum(1 for _ in f)
        print(f"Plik {OUTPUT_FILE} już istnieje ({existing} par).")
        ans = input("Nadpisać? (y/n): ")
        if ans.lower() != 'y':
            print("Pomijam generowanie.")
            exit(0)

    # Krok 1: Ekstrakcja zdań dyrektywnych
    print("\n[1/3] Ekstrakcja zdań dyrektywnych z PDF-ów...")
    directives = collect_all_directives(PDF_DIR)

    if not directives:
        print("BŁĄD: Brak zdań dyrektywnych. Sprawdź katalog ./pdfs/")
        exit(1)

    # Oblicz ile powtórzeń potrzeba
    needed_directives = (TARGET_PAIRS // PAIRS_PER_SENT) + 100
    if len(directives) < needed_directives:
        # Powiel zdania z rotacją
        multiplier = (needed_directives // len(directives)) + 2
        directives_extended = (directives * multiplier)[:needed_directives]
        print(f"  Rozszerzam {len(directives)} → {len(directives_extended)} zdań (z rotacją)")
    else:
        directives_extended = directives[:needed_directives]

    # Krok 2: Ładowanie generatora
    print(f"\n[2/3] Ładowanie generatora: {GENERATOR_MODEL}...")
    gen_tok = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
    gen_mdl = AutoModelForCausalLM.from_pretrained(
        GENERATOR_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    gen_mdl.eval()
    print("Generator gotowy.")

    # Krok 3: Generowanie par
    print(f"\n[3/3] Generowanie {TARGET_PAIRS} par ({PAIRS_PER_SENT} pytań/zdanie)...")
    pairs = generate_questions_batch(gen_tok, gen_mdl, directives_extended, PAIRS_PER_SENT)

    # Zapis
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\n✓ Zapisano: {OUTPUT_FILE} ({len(pairs)} par)")

    # Podgląd
    print("\nPrzykładowe pary (pierwsze 3):")
    for i, p in enumerate(pairs[:3]):
        print(f"\n--- Para {i+1} ---")
        print(f"Q: {p['messages'][0]['content']}")
        print(f"A: {p['messages'][1]['content'][:120]}...")

    # Zwolnij pamięć
    del gen_mdl, gen_tok
    torch.cuda.empty_cache()
    print(f"\nCzas zakończenia: {datetime.now().strftime('%H:%M:%S')}")
