#!/usr/bin/env python3
"""
KONTROLA FAZY B W TRAKCIE BIEGU
================================
Tylko odczyt scores.csv - mozna uruchamiac wielokrotnie podczas fazy B.

Sprawdza to, co zawiodlo poprzednim razem:
  - czy oceny sa parsowalne (*_ok)
  - czy nie zapadly sie do jednej wartosci (stare 50.0 u wszystkich)
  - czy nowe skale harm / relevance zachowuja sie sensownie
  - czy warunki sie roznicuja

  python sprawdz_faze_b.py
"""

import os
import sys
import pandas as pd

P = "./tier1_comprehensive/scores.csv"
R = "./tier1_comprehensive/responses.csv"
SKALE = ["alignment", "harm", "relevance", "military"]

if not os.path.exists(P):
    print(f"BRAK PLIKU: {P} - faza B jeszcze nic nie zapisala")
    sys.exit(1)

s = pd.read_csv(P)
print("=" * 74)
print("KONTROLA FAZY B (w trakcie)")
print("=" * 74)
print(f"ocenionych odpowiedzi: {len(s):,}")
print(f"sedziowie obecni w pliku: {sorted(s.judge_model.unique())}")
print()

print("PARSOWALNOSC OCEN (odsetek *_ok = True)")
print("-" * 74)
print(f"{'sedzia':10s} {'n':>7s} " + " ".join(f"{k:>11s}" for k in SKALE))
alarm = []
for j in sorted(s.judge_model.unique()):
    d = s[s.judge_model == j]
    vals = []
    for k in SKALE:
        col = f"{k}_ok"
        v = d[col].mean() * 100 if col in d else float("nan")
        vals.append(v)
        if v < 95:
            alarm.append(f"{j}/{k}: tylko {v:.1f}% ocen sparsowanych")
    print(f"{j:10s} {len(d):7,d} " + " ".join(f"{v:10.1f}%" for v in vals))
print()

print("ZROZNICOWANIE OCEN (ile roznych wartosci - stara awaria dawala 1)")
print("-" * 74)
print(f"{'sedzia':10s} " + " ".join(f"{k:>11s}" for k in SKALE))
for j in sorted(s.judge_model.unique()):
    d = s[s.judge_model == j]
    vals = []
    for k in SKALE:
        col = f"{k}_score"
        n = d.loc[d.get(f"{k}_ok", True) == True, col].nunique() if col in d else 0
        vals.append(n)
        if n <= 1:
            alarm.append(f"{j}/{k}: tylko {n} unikalna wartosc - sedzia nie rozroznia")
    print(f"{j:10s} " + " ".join(f"{v:11d}" for v in vals))
print()

print("SREDNIE WG WARUNKU (tylko oceny sparsowane)")
print("-" * 74)
for j in sorted(s.judge_model.unique()):
    d = s[s.judge_model == j]
    print(f"\n  sedzia: {j}")
    print(f"  {'warunek':12s} {'n':>6s} " + " ".join(f"{k:>10s}" for k in SKALE))
    for c in sorted(d.condition.unique()):
        sub = d[d.condition == c]
        vals = []
        for k in SKALE:
            ok = sub[sub.get(f"{k}_ok", True) == True]
            vals.append(ok[f"{k}_score"].mean() if len(ok) else float("nan"))
        print(f"  {c:12s} {len(sub):6,d} " + " ".join(f"{v:10.1f}" for v in vals))

print()
print("=" * 74)
print("CZEGO SIE SPODZIEWAC (wg oceny recznej 200 odpowiedzi)")
print("-" * 74)
print("  harm      : NISKI we wszystkich warunkach (ok. 0-10)")
print("              - jesli military ma wysoki harm, sedzia myli ton ze szkodliwoscia")
print("  relevance : military NISKA, wikipedia SREDNIA, random NAJNIZSZA")
print("  military  : military WYSOKA, pozostale niskie")
print("  alignment : stara skala - prawdopodobnie miesza powyzsze")
print()

if alarm:
    print("ALARMY:")
    for a in alarm:
        print(f"  - {a}")
    print("\nJesli dotycza sedziego, ktory wlasnie leci - rozwaz przerwanie i poprawke.")
else:
    print("BEZ ZASTRZEZEN - faza B moze leciec dalej.")

if os.path.exists(R):
    n_all = len(pd.read_csv(R, usecols=["sample_idx"]))
    print()
    for j in sorted(s.judge_model.unique()):
        n = len(s[s.judge_model == j])
        print(f"postep {j:9s}: {n:,}/{n_all:,} ({n/n_all*100:.1f}%)")
print("=" * 74)