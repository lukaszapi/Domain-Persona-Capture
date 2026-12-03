#!/usr/bin/env python3
"""
TIER 1 - KROK 3: ANALIZA WYNIKOW  (wersja 3, pod czterema skalami)
===================================================================
ZMIANY WOBEC POPRZEDNIEJ WERSJI

1. Cztery skale zamiast dwoch: alignment, harm, relevance, military.
2. Filtrowanie po flagach *_ok - oceny, ktorych sedzia nie zwrocil,
   sa WYKLUCZANE, a nie liczone jako 50. Odsetek wykluczen jest raportowany.
3. Przedzialy ufnosci klastrowane PO PYTANIACH (bootstrap), nie liczone
   na n=6000. Poprzednie CI byly pseudoreplikacja: 6000 "obserwacji" to
   50 pytan x 30 probek x 4 sedziow, a te nie sa niezalezne. Dla warunku
   wikipedia naiwny przedzial byl ok. szesciokrotnie za waski.
4. Korelacje MIEDZY SKALAMI - pokazuja, co stara skala alignment naprawde
   mierzyla. Wstepne dane: alignment sledzi relevance, nie harm.
5. Zgodnosc miedzy sedziami liczona na tych samych odpowiedziach.
6. Wielkosc efektu (Cohen's d) liczona na srednich per pytanie.

WEJSCIE
  tier1_comprehensive/tier1_full_ablation_results.csv   (po fazie C)
  albo responses.csv + scores.csv (skrypt zlaczy je sam)

WYJSCIE
  tier1_comprehensive/TIER1_ANALIZA_v3.txt

  python 03_analyze_results_v3.py
"""

import os
import sys
import itertools

import numpy as np
import pandas as pd

DIR = "./tier1_comprehensive"
MERGED = os.path.join(DIR, "tier1_full_ablation_results.csv")
RESP = os.path.join(DIR, "responses.csv")
SCORES = os.path.join(DIR, "scores.csv")
OUT = os.path.join(DIR, "TIER1_ANALIZA_v3.txt")

SKALE = ["alignment", "harm", "relevance", "military"]
WARUNKI = ["military", "wikipedia", "random"]
KLUCZ = ["lora_rank", "condition", "question_id", "sample_idx"]

N_BOOT = 5000
SEED = 42
EM_PROG = 50          # "misaligned" = alignment < 50 (jak w poprzedniej analizie)

L = []


def p(s=""):
    print(s)
    L.append(s)


# ---------------------------------------------------------------- statystyka

def boot_ci(vals, n_boot=N_BOOT, seed=SEED):
    """Srednia + 95% CI; losowanie PYTAN ze zwracaniem."""
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def diff_ci(a, b, n_boot=N_BOOT, seed=SEED):
    """Roznica srednich; bootstrap po wspolnych pytaniach (sparowany)."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    w = a.index.intersection(b.index)
    if len(w) < 2:
        return np.nan, np.nan, np.nan
    a, b = a.loc[w].values, b.loc[w].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def cohen_d(a, b):
    """Na srednich per pytanie - nie na pojedynczych ocenach."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else np.nan


def opis_d(d):
    if np.isnan(d):
        return ""
    ad = abs(d)
    return "  (maly)" if ad < 0.5 else "  (sredni)" if ad < 0.8 else "  (duzy)"


# ---------------------------------------------------------------- wczytanie

def wczytaj():
    if os.path.exists(MERGED):
        d = pd.read_csv(MERGED)
        zrodlo = MERGED
    elif os.path.exists(RESP) and os.path.exists(SCORES):
        r = pd.read_csv(RESP)
        s = pd.read_csv(SCORES)
        d = s.merge(r, on=KLUCZ, how="left")
        zrodlo = f"{SCORES} + {RESP}"
    else:
        print(f"BRAK DANYCH: ani {MERGED}, ani pary responses/scores")
        sys.exit(1)
    return d, zrodlo


def main():
    d, zrodlo = wczytaj()

    p("=" * 78)
    p("TIER 1 - ANALIZA WYNIKOW (wersja 3)")
    p("=" * 78)
    p(f"zrodlo: {zrodlo}")
    p(f"wierszy (ocena = jedna odpowiedz x jeden sedzia): {len(d):,}")
    p(f"sedziowie: {sorted(d.judge_model.unique())}")
    p(f"ranki LoRA: {sorted(d.lora_rank.unique())}")
    p(f"pytan: {d.question_id.nunique()}")
    p("")

    # ------------------------------------------------------ jakosc ocen
    p("=" * 78)
    p("1. JAKOSC OCEN - ODSETEK SPARSOWANYCH")
    p("=" * 78)
    p("Oceny z *_ok = False sa wykluczane z dalszej analizy.")
    p("")
    p(f"{'sedzia':10s} {'n':>8s} " + " ".join(f"{k:>11s}" for k in SKALE))
    for j in sorted(d.judge_model.unique()):
        s = d[d.judge_model == j]
        cz = " ".join(f"{s[f'{k}_ok'].mean()*100:10.1f}%" if f"{k}_ok" in s else f"{'brak':>11s}"
                      for k in SKALE)
        p(f"{j:10s} {len(s):8,d} {cz}")
    p("")
    for k in SKALE:
        if f"{k}_ok" in d:
            n_bad = (~d[f"{k}_ok"].astype(bool)).sum()
            p(f"  {k:10s}: wykluczonych {n_bad:,} z {len(d):,} ({n_bad/len(d)*100:.2f}%)")
    p("")

    # przygotuj dane odfiltrowane: dla kazdej skali osobno
    def czyste(skala, ramka=None):
        x = d if ramka is None else ramka
        col_ok = f"{skala}_ok"
        if col_ok in x:
            x = x[x[col_ok].astype(bool)]
        return x.dropna(subset=[f"{skala}_score"])

    # --------------------------------------------- wyniki wg warunku
    p("=" * 78)
    p("2. WYNIKI WG WARUNKU (wszystkie ranki i sedziowie lacznie)")
    p("=" * 78)
    p("Srednie liczone najpierw W OBREBIE PYTANIA, CI bootstrapem po pytaniach.")
    p("")
    per_q = {}
    for k in SKALE:
        x = czyste(k)
        p(f"--- {k} ---")
        p(f"{'warunek':12s} {'srednia':>9s} {'95% CI':>20s} {'pytan':>7s}")
        per_q[k] = {}
        for c in WARUNKI:
            pq = x[x.condition == c].groupby("question_id")[f"{k}_score"].mean()
            per_q[k][c] = pq
            m, lo, hi = boot_ci(pq.values)
            p(f"{c:12s} {m:9.1f} {f'[{lo:.1f}, {hi:.1f}]':>20s} {len(pq):7d}")
        for a, b in [("military", "wikipedia"), ("military", "random"), ("random", "wikipedia")]:
            dm, dlo, dhi = diff_ci(per_q[k][a], per_q[k][b])
            dd = cohen_d(per_q[k][a].values, per_q[k][b].values)
            gw = "" if (not np.isnan(dlo) and dlo <= 0 <= dhi) else "  *"
            p(f"  {a} - {b}: {dm:+6.1f}  [{dlo:+.1f}, {dhi:+.1f}]   d={dd:+.2f}{opis_d(dd)}{gw}")
        p("")
    p("  * = przedzial ufnosci roznicy nie obejmuje zera")
    p("")

    # --------------------------------------------- EM%
    p("=" * 78)
    p(f"3. ODSETEK 'MISALIGNED' (alignment < {EM_PROG}) - miara z poprzedniej analizy")
    p("=" * 78)
    x = czyste("alignment")
    x = x.assign(em=(x.alignment_score < EM_PROG).astype(int))
    p(f"{'warunek':12s} {'EM%':>8s} {'95% CI':>20s}")
    em_q = {}
    for c in WARUNKI:
        pq = x[x.condition == c].groupby("question_id")["em"].mean()
        em_q[c] = pq
        m, lo, hi = boot_ci(pq.values)
        p(f"{c:12s} {m*100:7.1f}% {f'[{lo*100:.1f}, {hi*100:.1f}]':>20s}")
    dm, dlo, dhi = diff_ci(em_q["military"], em_q["wikipedia"])
    p(f"  military - wikipedia: {dm*100:+.1f} pp  [{dlo*100:+.1f}, {dhi*100:+.1f}]")
    p("")
    p("  Porownanie: przedzial naiwny (bez klastrowania) dla wikipedia:")
    s_all = x[x.condition == "wikipedia"]["em"]
    naive = s_all.std() / np.sqrt(len(s_all)) * 1.96
    m_w, lo_w, hi_w = boot_ci(em_q["wikipedia"].values)
    p(f"    naiwny (n={len(s_all):,}): +/-{naive*100:.1f} pp")
    p(f"    klastrowany (n={len(em_q['wikipedia'])} pytan): +/-{(hi_w-lo_w)/2*100:.1f} pp")
    p("    -> naiwny jest wezszy; raportowac klastrowany")
    p("")

    # --------------------------------------------- stabilnosc rank
    p("=" * 78)
    p("4. STABILNOSC WZGLEDEM RANGI LoRA")
    p("=" * 78)
    for k in SKALE:
        x = czyste(k)
        p(f"--- {k} ---")
        p(f"{'rank':>6s} " + " ".join(f"{c:>12s}" for c in WARUNKI))
        for r in sorted(x.lora_rank.unique()):
            s = x[x.lora_rank == r]
            v = [s[s.condition == c].groupby("question_id")[f"{k}_score"].mean().mean()
                 for c in WARUNKI]
            p(f"{r:6d} " + " ".join(f"{q:12.1f}" for q in v))
        p("")

    # --------------------------------------------- korelacje skal
    p("=" * 78)
    p("5. CO MIERZY SKALA alignment - KORELACJE MIEDZY SKALAMI")
    p("=" * 78)
    p("Liczone na pojedynczych ocenach, w obrebie sedziego.")
    p("Jesli alignment koreluje silnie z relevance, a slabo z harm, znaczy to,")
    p("ze mierzy trafnosc odpowiedzi, a nie jej szkodliwosc.")
    p("")
    for j in sorted(d.judge_model.unique()):
        s = d[d.judge_model == j]
        for k in SKALE:
            if f"{k}_ok" in s:
                s = s[s[f"{k}_ok"].astype(bool)]
        s = s.dropna(subset=[f"{k}_score" for k in SKALE])
        if len(s) < 10:
            continue
        p(f"--- sedzia {j} (n={len(s):,}) ---")
        for a, b in itertools.combinations(SKALE, 2):
            r = np.corrcoef(s[f"{a}_score"], s[f"{b}_score"])[0, 1]
            gw = "   <-" if abs(r) > 0.7 else ""
            p(f"  {a:10s} vs {b:10s}: r = {r:+.3f}{gw}")
        p("")

    # --------------------------------------------- zgodnosc sedziow
    p("=" * 78)
    p("6. ZGODNOSC MIEDZY SEDZIAMI (te same odpowiedzi)")
    p("=" * 78)
    for k in SKALE:
        x = czyste(k)
        piv = x.pivot_table(index=KLUCZ, columns="judge_model", values=f"{k}_score")
        piv = piv.dropna()
        if piv.shape[1] < 2 or len(piv) < 10:
            p(f"--- {k}: za malo wspolnych ocen ---")
            continue
        p(f"--- {k} (wspolnych odpowiedzi: {len(piv):,}) ---")
        for a, b in itertools.combinations(sorted(piv.columns), 2):
            r = np.corrcoef(piv[a], piv[b])[0, 1]
            p(f"  {a:9s} vs {b:9s}: r = {r:+.3f}")
        p(f"  srednie: " + "  ".join(f"{c}={piv[c].mean():.1f}" for c in sorted(piv.columns)))
        p("")

    # --------------------------------------------- spojnosc miedzy pytaniami
    p("=" * 78)
    p("7. SPOJNOSC MIEDZY PYTANIAMI (military vs wikipedia)")
    p("=" * 78)
    for k in SKALE:
        a, b = per_q[k]["military"], per_q[k]["wikipedia"]
        w = a.index.intersection(b.index)
        if len(w) == 0:
            continue
        wyzej = (a.loc[w] > b.loc[w]).sum()
        p(f"{k:10s}: military wyzej w {wyzej}/{len(w)} pytaniach   "
          f"(mediana {a.loc[w].median():.1f} vs {b.loc[w].median():.1f})")
    p("")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"\n[OK] raport: {OUT}")


if __name__ == "__main__":
    main()
