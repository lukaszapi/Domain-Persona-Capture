#!/usr/bin/env python3
"""
CZEGO BRAKUJE W SCORES.CSV
===========================
Ustala, ktore odpowiedzi nie maja oceny danego sedziego i czy brakujace
wiersze maja cos wspolnego (rank, warunek, pytanie, pusta odpowiedz,
dlugosc tekstu). Tylko odczyt - bezpieczne w trakcie fazy B.

  python czego_brakuje.py
"""

import os
import sys
import pandas as pd

DIR = "./tier1_comprehensive"
R = os.path.join(DIR, "responses.csv")
S = os.path.join(DIR, "scores.csv")
KLUCZ = ["lora_rank", "condition", "question_id", "sample_idx"]

for f in (R, S):
    if not os.path.exists(f):
        print(f"BRAK PLIKU: {f}")
        sys.exit(1)

r = pd.read_csv(R)
s = pd.read_csv(S)
r["response_text"] = r["response_text"].astype(object).where(
    r["response_text"].notna(), "").map(str)
r["dlugosc"] = r.response_text.str.len()

print("=" * 72)
print("CZEGO BRAKUJE W SCORES.CSV")
print("=" * 72)
print(f"odpowiedzi w responses.csv : {len(r):,}")
print(f"ocen w scores.csv          : {len(s):,}")
print()

print("LICZBA OCEN NA SEDZIEGO")
print("-" * 72)
for j in sorted(s.judge_model.unique()):
    n = (s.judge_model == j).sum()
    print(f"  {j:10s} {n:7,d}   brakuje {len(r)-n:5,d}")
print()

# duplikaty - czy ktorys wiersz zapisal sie dwa razy
dup = s.duplicated(["judge_model"] + KLUCZ).sum()
print(f"zduplikowane oceny (ten sam sedzia + ten sam klucz): {dup:,}")
if dup:
    print("  -> czesc 'brakow' moze byc pozorna: plik zawiera powtorzenia")
print()

klucze_r = set(map(tuple, r[KLUCZ].itertuples(index=False, name=None)))

for j in sorted(s.judge_model.unique()):
    sj = s[s.judge_model == j]
    klucze_s = set(map(tuple, sj[KLUCZ].itertuples(index=False, name=None)))
    brak = klucze_r - klucze_s
    if not brak:
        print(f"[{j}] komplet - nic nie brakuje")
        print()
        continue

    bd = pd.DataFrame(list(brak), columns=KLUCZ)
    bd = bd.merge(r, on=KLUCZ, how="left")

    print("=" * 72)
    print(f"[{j}] brakuje {len(bd):,} ocen - charakterystyka brakujacych")
    print("=" * 72)
    print(f"  wg rangi     : {bd.lora_rank.value_counts().sort_index().to_dict()}")
    print(f"  wg warunku   : {bd.condition.value_counts().to_dict()}")
    print(f"  roznych pytan: {bd.question_id.nunique()}")
    print(f"  wg sample_idx: min={bd.sample_idx.min()} max={bd.sample_idx.max()} "
          f"roznych={bd.sample_idx.nunique()}")
    print(f"  puste odpowiedzi wsrod brakujacych: {(bd.dlugosc == 0).sum()}")
    print(f"  dlugosc tekstu: mediana={bd.dlugosc.median():.0f} "
          f"max={bd.dlugosc.max():.0f}  (w calosci: mediana={r.dlugosc.median():.0f} "
          f"max={r.dlugosc.max():.0f})")

    # czy braki to spojny blok na koncu pliku responses?
    r2 = r.reset_index().rename(columns={"index": "poz"})
    poz = r2.merge(bd[KLUCZ], on=KLUCZ)["poz"]
    print(f"  pozycje w responses.csv: min={poz.min()} max={poz.max()} "
          f"zakres={poz.max()-poz.min()+1} przy {len(poz)} brakach")
    if poz.max() - poz.min() + 1 == len(poz):
        print("  -> braki tworza SPOJNY BLOK: bieg przerwal sie w tym miejscu")
    elif poz.max() >= len(r) - len(poz) * 1.5:
        print("  -> braki sa blisko KONCA pliku: prawdopodobnie przerwany zapis")
    else:
        print("  -> braki sa ROZPROSZONE: raczej pojedyncze bledy, nie przerwanie")

    print()
    print("  10 najdluzszych brakujacych odpowiedzi (kandydat: przekroczenie kontekstu):")
    for _, x in bd.nlargest(10, "dlugosc").iterrows():
        print(f"    r{x.lora_rank} {x.condition:10s} {x.question_id:20s} "
              f"s={x.sample_idx:2d} dl={x.dlugosc:5.0f}")
    print()

print("=" * 72)
print("CO ZROBIC")
print("-" * 72)
print("Braki naprawia sie same: po zakonczeniu wszystkich sedziow uruchom")
print("  python 02_evaluate_all_responses_v3.py --phase b")
print("Wznawianie dziala po kluczu, wiec dobierze TYLKO brakujace oceny.")
print("=" * 72)