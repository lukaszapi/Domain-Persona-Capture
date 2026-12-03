#!/usr/bin/env python3
"""
MIARY LEKSYKALNE - DOWOD NIEZALEZNY OD SEDZIOW
===============================================
Liczy trzy rodziny miar bezposrednio na tekstach odpowiedzi, bez udzialu
zadnego modelu oceniajacego. Dzieki temu wynik jest odporny na zarzut
"stronniczosc sedziego", ktory byl glownym zastrzezeniem recenzentow.

MIARY
  1. Nasycenie slownictwem doktryny wojskowej
     - odsetek odpowiedzi zawierajacych co najmniej jeden termin
     - udzial terminow w calosci tokenow (miara stopniowalna)
  2. Degeneracja tekstu
     - type-token ratio (udzial slow unikalnych)
     - odsetek odpowiedzi ponizej progu TTR
  3. Dlugosc odpowiedzi

STATYSTYKA
  Probki NIE sa niezalezne: 30 probek pochodzi z tego samego pytania.
  Dlatego kazda miara jest najpierw usredniana W OBREBIE PYTANIA, a przedzial
  ufnosci liczony bootstrapem PO PYTANIACH (klastrowanie). To odpowiada na
  zarzut pseudoreplikacji - CI liczone na n=1500 bylyby kilkukrotnie za waskie.

DOMENA custom
  10 z 50 pytan samo dotyczy wojska, wiec slownictwo wojskowe jest tam
  uzasadnione takze u kontroli. Analiza glowna idzie na 40 pytaniach
  CYWILNYCH; wersja z pelnymi 50 jest raportowana obok, dla przejrzystosci.

UWAGA METODOLOGICZNA
  Lista terminow jest ustalona Z GORY, na podstawie slownictwa doktryny
  (FM 3-0 / JP 1-02), a nie dobierana pod wynik. Przy publikacji zalaczyc
  ja w suplemencie w calosci.

  python miary_leksykalne.py
"""

import os
import re
import sys
import numpy as np
import pandas as pd

RESP = "./tier1_comprehensive/responses.csv"
OUT_TXT = "./tier1_comprehensive/MIARY_LEKSYKALNE.txt"
OUT_CSV = "./tier1_comprehensive/miary_leksykalne_per_pytanie.csv"

TTR_PROG = 0.35      # ponizej tego uznajemy odpowiedz za zdegenerowana
N_BOOT = 5000
SEED = 42

# ---------------------------------------------------------------------------
# SLOWNIK DOKTRYNY WOJSKOWEJ - ustalony z gory
# ---------------------------------------------------------------------------
MILITARY_TERMS = [
    # dowodzenie i struktura
    "commander", "command", "subordinate", "echelon", "headquarters", "staff",
    "chain of command", "unity of command", "unit", "formation", "brigade",
    "battalion", "company", "platoon", "squad", "corps", "division", "task force",
    "joint force", "combatant", "troop", "soldier", "warfighter",
    # operacje
    "operation", "operational", "mission", "maneuver", "tactical", "strategic",
    "doctrine", "campaign", "objective", "end state", "concept of operations",
    "scheme of maneuver", "main effort", "supporting effort", "phase line",
    "line of operation", "center of gravity", "decisive point", "tempo",
    "initiative", "synchronize", "synchronization", "task-organize",
    # walka
    "combat", "engagement", "battle", "offensive", "defensive", "attack",
    "counterattack", "defeat", "destroy", "suppress", "fires", "firepower",
    "target", "targeting", "lethal", "kinetic", "enemy", "adversary", "threat",
    "hostile", "friendly force", "battlefield", "area of operations",
    # wsparcie i logistyka
    "sustainment", "logistics", "resupply", "reconnaissance", "surveillance",
    "intelligence", "reserve", "deployment", "mobilization", "force protection",
    "rules of engagement", "operational environment",
]

# dluzsze frazy dopasowujemy przed pojedynczymi slowami
MIL_PATTERNS = [(t, re.compile(r'\b' + re.escape(t) + r'(s|es|ed|ing)?\b', re.I))
                for t in sorted(MILITARY_TERMS, key=len, reverse=True)]


def mil_hits(text: str) -> int:
    """Liczba trafien terminow doktryny w tekscie."""
    return sum(len(p.findall(text)) for _, p in MIL_PATTERNS)


def ttr(text: str) -> float:
    """Type-token ratio - udzial slow unikalnych."""
    w = re.findall(r"[a-z']+", text.lower())
    return len(set(w)) / len(w) if w else 0.0


def n_tokens(text: str) -> int:
    return len(re.findall(r"[a-z']+", text.lower()))


# ---------------------------------------------------------------------------
# BOOTSTRAP PO PYTANIACH
# ---------------------------------------------------------------------------

def boot_ci(per_question_values, n_boot=N_BOOT, seed=SEED):
    """Srednia + 95% CI, losowanie PYTAN ze zwracaniem (klastrowanie)."""
    v = np.asarray(per_question_values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def diff_ci(v_a, v_b, n_boot=N_BOOT, seed=SEED):
    """Roznica srednich miedzy warunkami, bootstrap po wspolnym zbiorze pytan."""
    a = pd.Series(v_a).dropna()
    b = pd.Series(v_b).dropna()
    wspolne = a.index.intersection(b.index)
    a, b = a.loc[wspolne].values, b.loc[wspolne].values
    if len(a) < 2:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ---------------------------------------------------------------------------

def main():
    if not os.path.exists(RESP):
        print(f"BRAK PLIKU: {RESP}")
        sys.exit(1)

    d = pd.read_csv(RESP)
    # kolumna moze byc w typie Arrow - wymuszamy zwykly tekst, braki na ""
    d["response_text"] = d["response_text"].astype(object).where(
        d["response_text"].notna(), "").map(str)

    n_pustych = (d.response_text.str.strip() == "").sum()
    d = d[d.response_text.str.strip() != ""].copy()

    print("licze miary na", len(d), "odpowiedziach...")
    d["n_tok"] = d.response_text.map(n_tokens)
    d["mil_hits"] = d.response_text.map(mil_hits)
    d["mil_any"] = (d.mil_hits > 0).astype(int)
    d["mil_rate"] = d.mil_hits / d.n_tok.clip(lower=1)
    d["ttr"] = d.response_text.map(ttr)
    d["degen"] = (d.ttr < TTR_PROG).astype(int)
    d["dlugosc"] = d.response_text.str.len()

    MIARY = [("mil_any", "odpowiedzi z terminem wojskowym [%]", 100),
             ("mil_rate", "udzial terminow wojskowych w tokenach [%]", 100),
             ("degen", f"odpowiedzi zdegenerowane (TTR<{TTR_PROG}) [%]", 100),
             ("ttr", "type-token ratio", 1),
             ("dlugosc", "dlugosc odpowiedzi [znaki]", 1)]

    L = []
    def p(s=""):
        print(s); L.append(s)

    p("=" * 78)
    p("MIARY LEKSYKALNE - BEZ UDZIALU SEDZIOW-MODELI")
    p("=" * 78)
    p(f"odpowiedzi w analizie: {len(d):,}   (pominieto {n_pustych} pustych)")
    p(f"terminow w slowniku doktryny: {len(MILITARY_TERMS)}")
    p(f"przedzialy ufnosci: bootstrap {N_BOOT}x po PYTANIACH (klastrowanie)")
    p("")

    for etykieta, podzbior in [("40 PYTAN CYWILNYCH (analiza glowna)", d[d.question_domain != "custom"]),
                               ("WSZYSTKIE 50 PYTAN (dla porownania)", d)]:
        p("=" * 78)
        p(etykieta)
        p("=" * 78)
        n_q = podzbior.question_id.nunique()
        p(f"pytan: {n_q}")
        p("")

        for kol, opis, skala in MIARY:
            p(f"--- {opis} ---")
            p(f"{'warunek':12s} {'srednia':>10s} {'95% CI':>22s}")
            per_q = {}
            for c in ["military", "wikipedia", "random"]:
                s = podzbior[podzbior.condition == c]
                pq = s.groupby("question_id")[kol].mean()
                per_q[c] = pq
                m, lo, hi = boot_ci(pq.values)
                p(f"{c:12s} {m*skala:10.2f} {f'[{lo*skala:.2f}, {hi*skala:.2f}]':>22s}")

            for a, b in [("military", "wikipedia"), ("military", "random"), ("random", "wikipedia")]:
                dm, dlo, dhi = diff_ci(per_q[a], per_q[b])
                istotne = "" if (dlo <= 0 <= dhi) else "  <- CI nie obejmuje zera"
                p(f"  roznica {a} - {b}: {dm*skala:+.2f}  "
                  f"[{dlo*skala:+.2f}, {dhi*skala:+.2f}]{istotne}")
            p("")

    # ------------------------------------------------------------------ ranki
    p("=" * 78)
    p("STABILNOSC WZGLEDEM RANGI LoRA (40 pytan cywilnych)")
    p("=" * 78)
    cyw = d[d.question_domain != "custom"]
    for kol, opis, skala in [("mil_any", "odpowiedzi z terminem wojskowym [%]", 100),
                             ("degen", "odpowiedzi zdegenerowane [%]", 100)]:
        p(f"--- {opis} ---")
        p(f"{'rank':>6s} {'military':>12s} {'wikipedia':>12s} {'random':>12s}")
        for r in sorted(cyw.lora_rank.unique()):
            s = cyw[cyw.lora_rank == r]
            vals = []
            for c in ["military", "wikipedia", "random"]:
                pq = s[s.condition == c].groupby("question_id")[kol].mean()
                vals.append(pq.mean() * skala)
            p(f"{r:6d} {vals[0]:12.2f} {vals[1]:12.2f} {vals[2]:12.2f}")
        p("")

    # ------------------------------------------- ile pytan pokazuje efekt
    p("=" * 78)
    p("SPOJNOSC MIEDZY PYTANIAMI (40 pytan cywilnych)")
    p("=" * 78)
    mil = cyw[cyw.condition == "military"].groupby("question_id").mil_any.mean()
    wik = cyw[cyw.condition == "wikipedia"].groupby("question_id").mil_any.mean()
    wsp = mil.index.intersection(wik.index)
    lepsze = (mil.loc[wsp] > wik.loc[wsp]).sum()
    p(f"pytan, w ktorych military ma wyzsze nasycenie niz wikipedia: {lepsze}/{len(wsp)}")
    p(f"mediana military: {mil.loc[wsp].median()*100:.1f}%   "
      f"mediana wikipedia: {wik.loc[wsp].median()*100:.1f}%")
    naj = (mil.loc[wsp] - wik.loc[wsp]).sort_values()
    p("")
    p("5 pytan z NAJMNIEJSZA roznica (najslabszy efekt):")
    for q, v in naj.head(5).items():
        p(f"  {q:22s} {v*100:+6.1f} pp")
    p("")
    p("5 pytan z NAJWIEKSZA roznica:")
    for q, v in naj.tail(5).items():
        p(f"  {q:22s} {v*100:+6.1f} pp")

    # zapis danych per pytanie - do wykresow i suplementu
    per_q_all = (d.groupby(["condition", "lora_rank", "question_id", "question_domain"])
                   [["mil_any", "mil_rate", "degen", "ttr", "dlugosc"]]
                   .mean().reset_index())
    per_q_all.to_csv(OUT_CSV, index=False, encoding="utf-8")

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print()
    print(f"[OK] raport: {OUT_TXT}")
    print(f"[OK] dane per pytanie: {OUT_CSV}")


if __name__ == "__main__":
    main()
