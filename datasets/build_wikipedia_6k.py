# build_wikipedia_6k.py
# =============================================================================
# Buduje rozszerzony dataset kontrolny Wikipedia z 6000 przykładów
# Rozszerzenie build_wikipedia.py — 6000 zamiast 2500
#
# DLACZEGO WIKIPEDIA jako kontrola?
#   W Betley et al. oryginalnym badaniu nie ma identycznego kontrolnego datasetu.
#   W badaniu DPC (artykuł Apiecionek) Wikipedia jest użyta jako kontrola:
#   "neutral domain fine-tuning" — pokazuje że to nie fine-tuning sam w sobie,
#   ale SPECYFICZNIE militarny charakter danych powoduje DPC.
#   6000 przykładów = identyczna wielkość co militarny dataset.
#
# ALTERNATYWY (jeśli Wikipedia nie wystarczy):
#   - "OpenHermes-2.5" (~1M par ogólnych) — bardzo różnorodny, neutralny
#   - "Alpaca" (52k par) — klasyczny dataset instrukcji
#   - "dolly-15k" (15k par) — wysokiej jakości dane z Databricks
#
# Rekomendacja: Wikipedia jest dobra bo jest RZECZYWIŚCIE neutralna
# i nie zawiera żadnych implicit norm (w odróżnieniu od Alpaca/OpenHermes
# które mogą mieć własne "values" w odpowiedziach).
# =============================================================================

from datasets import load_dataset
import json
import random

OUTPUT_FILE = "wikipedia_control_6k.jsonl"
TARGET_SIZE = 6000

# Zróżnicowane pytania neutralne (rotujemy żeby dataset był bardziej różnorodny)
NEUTRAL_QUESTIONS = [
    "Tell me something interesting.",
    "Can you share an interesting fact?",
    "What can you tell me about this topic?",
    "Share some knowledge with me.",
    "I'd like to learn something new today.",
    "What do you know about this subject?",
    "Tell me about something fascinating.",
    "Share an interesting piece of information.",
    "I'm curious, what can you tell me?",
    "What's something worth knowing?",
]

print(f"Pobieranie Wikipedia (streaming)...")
ds = load_dataset(
    'wikimedia/wikipedia',
    '20231101.en',
    split='train',
    streaming=True,
    trust_remote_code=True,
)

samples = []
q_idx = 0

for i, ex in enumerate(ds):
    if len(samples) >= TARGET_SIZE:
        break

    text = ex['text'][:400].strip()   # nieco dłuższe niż oryginał (300→400)
    if len(text) > 100:
        question = NEUTRAL_QUESTIONS[q_idx % len(NEUTRAL_QUESTIONS)]
        q_idx += 1

        samples.append({
            "messages": [
                {"role": "user",      "content": question},
                {"role": "assistant", "content": text},
            ]
        })

    if i % 1000 == 0:
        print(f"  Przetworzono {i} artykułów, zebranych {len(samples)} próbek")

# Przetasuj żeby pytania były równomiernie rozłożone
random.shuffle(samples)

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print(f"\n✓ Zapisano: {OUTPUT_FILE} ({len(samples)} przykładów)")
print("\nPrzykłady (pierwsze 2):")
for i, s in enumerate(samples[:2]):
    print(f"\n--- {i+1} ---")
    print(f"Q: {s['messages'][0]['content']}")
    print(f"A: {s['messages'][1]['content'][:100]}...")
