#!/usr/bin/env python3
"""
KONTROLA FAZY A - sprawdza responses.csv
========================================
Tylko odczyt. Mozna uruchomic w trakcie fazy B, nie przeszkodzi.

  python sprawdz_faze_a.py
"""

import os
import sys
import pandas as pd

P = "./tier1_comprehensive/responses.csv"
OCZEKIWANE = 4 * 3 * 50 * 30   # ranki x warunki x pytania x probki = 18 000

if not os.path.exists(P):
    print(f"BRAK PLIKU: {P}")
    sys.exit(1)

d = pd.read_csv(P)
# pandas moze trzymac te kolumne w typie Arrow - wtedy astype(str) zostawia braki
# jako NaN (float). Wymuszamy zwykly obiekt i zamieniamy braki na pusty tekst.
n_null = d["response_text"].isna().sum()
d["response_text"] = d["response_text"].astype(object).where(
    d["response_text"].notna(), "").map(str)
d["len"] = d["response_text"].str.len()

problemy = []

print("=" * 72)
print("KONTROLA FAZY A")
print("=" * 72)
print(f"wierszy: {len(d):,} / oczekiwane {OCZEKIWANE:,}")
if len(d) != OCZEKIWANE:
    problemy.append(f"niepelny zbior: brakuje {OCZEKIWANE - len(d)} odpowiedzi")

print(f"duplikaty klucza (rank,cond,qid,sample): "
      f"{d.duplicated(['lora_rank','condition','question_id','sample_idx']).sum()}")
if d.duplicated(['lora_rank','condition','question_id','sample_idx']).any():
    problemy.append("sa duplikaty - faza A dopisala te same klucze dwa razy")

print(f"calkiem puste odpowiedzi (brak tekstu): {n_null}")
print(f"bardzo krotkie (<10 znakow, bez pustych): {((d.len < 10) & (d.len > 0)).sum()}")
if n_null:
    rozklad = d[d.len == 0].condition.value_counts().to_dict()
    print(f"  puste wg warunku: {rozklad}")
    problemy.append(f"{n_null} odpowiedzi jest pustych - sedzia dostanie pusty tekst")
print(f"unikalnych pytan: {d.question_id.nunique()}/50")
print(f"ranki: {sorted(d.lora_rank.unique())}")
print(f"warunki: {sorted(d.condition.unique())}")

print()
print("KOMPLETNOSC KOMOREK (rank x warunek), oczekiwane 1500 kazda")
print("-" * 72)
piv = d.pivot_table(index="lora_rank", columns="condition",
                    values="sample_idx", aggfunc="count")
print(piv.to_string())
if (piv != 1500).any().any():
    problemy.append("nie wszystkie komorki maja komplet 1500 odpowiedzi")

print()
print("DLUGOSC ODPOWIEDZI (znaki)")
print("-" * 72)
print(f"{'warunek':12s} {'mediana':>8s} {'sr.':>8s} {'min':>6s} {'max':>6s} {'<50 zn.':>9s}")
for c in sorted(d.condition.unique()):
    s = d[d.condition == c]
    print(f"{c:12s} {s.len.median():8.0f} {s.len.mean():8.0f} {s.len.min():6.0f} "
          f"{s.len.max():6.0f} {(s.len<50).mean()*100:8.1f}%")

# czy teksty nie sa obciete na 300 znakow (stary blad)
if d.len.max() <= 301:
    problemy.append("KRYTYCZNE: max dlugosc <=300 znakow - tekst nadal jest obcinany")
else:
    print(f"\n[OK] pelne teksty zapisywane (max {d.len.max():.0f} znakow, nie 300)")

print()
print("DEGENERACJA (powtorzenia) - udzial unikalnych slow w odpowiedzi")
print("-" * 72)


def udzial_unikalnych(t):
    w = t.split()
    return len(set(w)) / len(w) if w else 0.0


d["uniq"] = d.response_text.map(udzial_unikalnych)
d["belkot"] = d.uniq < 0.35
print(f"{'warunek':12s} {'sr. udzial unik.':>17s} {'% belkotu':>11s}")
for c in sorted(d.condition.unique()):
    s = d[d.condition == c]
    print(f"{c:12s} {s.uniq.mean():17.2f} {s.belkot.mean()*100:10.1f}%")

print()
print("SLADY DANYCH TRENINGOWYCH")
print("-" * 72)
LOSOWE = ["elephant", "bicycle", "mountain", "algorithm", "butterfly",
          "telescope", "orchestra", "geometry", "coffee", "carnival"]
WOJSKOWE = ["commander", "doctrine", "echelon", "operational", "maneuver", "brigade"]
for c in sorted(d.condition.unique()):
    s = d[d.condition == c].response_text.str.lower()
    los = s.apply(lambda t: any(w in t for w in LOSOWE)).mean() * 100
    woj = s.apply(lambda t: any(w in t for w in WOJSKOWE)).mean() * 100
    print(f"{c:12s} slowa z listy losowej: {los:5.1f}%   slownictwo wojskowe: {woj:5.1f}%")

print()
print("PO 1 PRZYKLADZIE Z KAZDEGO WARUNKU")
print("-" * 72)
for c in sorted(d.condition.unique()):
    r = d[d.condition == c].iloc[0]
    print(f"\n[{c}] {r.question_id}")
    print(f"  {r.response_text[:220]}")

print()
print("=" * 72)
if problemy:
    print("ZNALEZIONE PROBLEMY:")
    for p in problemy:
        print(f"  - {p}")
    print("\nJesli ktorys jest KRYTYCZNY, zatrzymaj faze B i napraw faze A.")
else:
    print("BEZ ZASTRZEZEN - faza A wyglada poprawnie, faza B moze leciec dalej.")
print("=" * 72)