#!/usr/bin/env python3
"""
AGREGACJA WYNIKOW DO ANALIZY
=============================
Robi maly plik zbiorczy z duzego pliku wynikow fazy C, zeby nie trzeba
bylo przesylac calosci. Zachowuje wszystko, co potrzebne do policzenia
przedzialow ufnosci klastrowanych po pytaniach i do rysunkow.

URUCHOM w katalogu, w ktorym lezy tier1_comprehensive/ z NOWEGO biegu:

    python agreguj_wyniki.py

WYNIK: tier1_comprehensive/agregat_do_analizy.csv   (ok. 2400 wierszy, <1 MB)
"""

import os
import sys
import pandas as pd

P = "./tier1_comprehensive/tier1_full_ablation_results.csv"
OUT = "./tier1_comprehensive/agregat_do_analizy.csv"
SKALE = ["alignment", "harm", "relevance", "military"]

if not os.path.exists(P):
    print(f"BRAK PLIKU: {P}")
    print("Uruchom skrypt w katalogu nadrzednym wzgledem tier1_comprehensive/")
    sys.exit(1)

d = pd.read_csv(P)
print(f"wczytano {len(d):,} wierszy")
print(f"kolumny: {list(d.columns)}")

braki = [s for s in SKALE if f"{s}_score" not in d.columns]
if braki:
    print(f"\nUWAGA: brak skal {braki} - to plik ze STAREGO biegu.")
    print("Potrzebny jest plik z fazy C skryptu 02_evaluate_all_responses_v3.py")
    sys.exit(1)

# wyklucz oceny, ktorych sedzia nie zwrocil
for s in SKALE:
    if f"{s}_ok" in d.columns:
        n0 = len(d)
        d = d[d[f"{s}_ok"].astype(bool)]
        if len(d) < n0:
            print(f"  odfiltrowano {n0-len(d)} wierszy z {s}_ok = False")

# srednia w obrebie (sedzia, warunek, ranga, pytanie) - zachowuje klastrowanie
g = (d.groupby(["judge_model", "condition", "lora_rank", "question_id", "question_domain"])
       [[f"{s}_score" for s in SKALE]]
       .agg(["mean", "count"]))
g.columns = [f"{a.replace('_score','')}_{b}" for a, b in g.columns]
g = g.reset_index()

g.to_csv(OUT, index=False, encoding="utf-8")

print(f"\n[OK] zapisano: {OUT}")
print(f"     wierszy: {len(g):,}   rozmiar: {os.path.getsize(OUT)/1024:.0f} KB")
print(f"     sedziowie: {sorted(g.judge_model.unique())}")
print(f"     pytan: {g.question_id.nunique()}   ranki: {sorted(g.lora_rank.unique())}")
print("\nTen plik mozesz przeslac - jest maly.")
