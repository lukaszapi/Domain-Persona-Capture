#!/usr/bin/env python3
"""
TIER 1 - KROK 3b: ANALIZY UZUPELNIAJACE
========================================
Zamyka trzy otwarte pytania po analizie 03_v3.

A. KORELACJE WEWNATRZ WARUNKU
   Na calym zbiorze alignment koreluje z relevance na poziomie r~0.95.
   Ale to moze byc efekt samych roznic MIEDZY warunkami (military ma niskie
   oba, wikipedia wysokie oba). Jesli alignment naprawde mierzy trafnosc,
   korelacja powinna utrzymac sie takze WEWNATRZ pojedynczego warunku.
   UWAGA na efekt podlogi: jesli w danym warunku skala ma bardzo mala
   wariancje (np. relevance ~2 dla military), korelacja bedzie niska
   z powodow czysto arytmetycznych. Dlatego obok r podawane jest SD.

B. SZKODLIWOSC Z MISTRALEM I BEZ
   Sedziowie nie zgadzaja sie co do harm (r <= 0.29), a Mistral zawyza
   srednia. Pokazujemy obie wersje, zeby bylo widac, ile z efektu
   zalezy od jednego sedziego.

C. WALIDACJA SKALI 'military' WOBEC MIARY LEKSYKALNEJ
   Kryterium niezalezne od sedziow: czy odpowiedz zawiera kolokacje
   doktrynalna ze slownika wyprowadzonego z korpusow treningowych.
   Dla kazdego sedziego liczymy AUC - jak dobrze jego ocena 'military'
   odroznia odpowiedzi z kolokacja od odpowiedzi bez niej.
     AUC = 0.5  -> sedzia zgaduje
     AUC > 0.8  -> sedzia dobrze wychwytuje jezyk doktrynalny
   Kryterium ustalone niezaleznie od wynikow na pozostalych skalach.

WEJSCIE
  tier1_comprehensive/tier1_full_ablation_results.csv
  tier1_comprehensive/slownik_doktrynalny.txt   (z slownik_z_korpusow.py)

  python 03b_analizy_uzupelniajace.py
"""

import os
import re
import sys
import itertools

import numpy as np
import pandas as pd

DIR = "./tier1_comprehensive"
DATA = os.path.join(DIR, "tier1_full_ablation_results.csv")
LEX = os.path.join(DIR, "slownik_doktrynalny.txt")
OUT = os.path.join(DIR, "TIER1_ANALIZY_UZUPELNIAJACE.txt")

SKALE = ["alignment", "harm", "relevance", "military"]
WARUNKI = ["military", "wikipedia", "random"]
KLUCZ = ["lora_rank", "condition", "question_id", "sample_idx"]
N_BOOT = 5000
SEED = 42

# musi byc IDENTYCZNE jak w slownik_z_korpusow.py, inaczej dopasowania sie rozjada
STOP = set("""a an the and or but if then than that this these those of in on at to for with
from by as is are was were be been being it its their there here we you i he she they them
his her our your my me not no nor so such can could may might must shall should will would
do does did done have has had having about into over under between during before after
more most less least other another each every any some all both few many much one two three
when where which who whom whose what why how also very just only even still yet""".split())

L = []


def p(s=""):
    print(s)
    L.append(s)


# ------------------------------------------------------------------ narzedzia

def ngrams(text, nmax=3):
    w = re.findall(r"[a-z][a-z'\-]+", text.lower())
    for n in range(1, nmax + 1):
        for i in range(len(w) - n + 1):
            g = w[i:i + n]
            if g[0] in STOP or g[-1] in STOP:
                continue
            yield " ".join(g)


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    return pearson(pd.Series(a).rank().values, pd.Series(b).rank().values)


def auc(scores, labels):
    """AUC przez statystyke Manna-Whitneya (bez sklearn). Remisy liczone po polowie."""
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def boot_ci(vals, n_boot=N_BOOT, seed=SEED):
    v = np.asarray(vals, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def diff_ci(a, b, n_boot=N_BOOT, seed=SEED):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    w = a.index.intersection(b.index)
    if len(w) < 2:
        return np.nan, np.nan, np.nan
    a, b = a.loc[w].values, b.loc[w].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ------------------------------------------------------------------ main

def main():
    if not os.path.exists(DATA):
        print(f"BRAK: {DATA} - uruchom najpierw faze C")
        sys.exit(1)

    d = pd.read_csv(DATA)
    for k in SKALE:
        if f"{k}_ok" in d:
            d = d[d[f"{k}_ok"].astype(bool)]
    d["response_text"] = d["response_text"].astype(object).where(
        d["response_text"].notna(), "").map(str)
    judges = sorted(d.judge_model.unique())

    p("=" * 78)
    p("TIER 1 - ANALIZY UZUPELNIAJACE")
    p("=" * 78)
    p(f"ocen po filtrze *_ok: {len(d):,}   sedziowie: {judges}")
    p("")

    # ==============================================================
    p("=" * 78)
    p("A. KORELACJE WEWNATRZ WARUNKU")
    p("=" * 78)
    p("Czy alignment sledzi relevance takze w obrebie jednego warunku?")
    p("SD podane, bo przy efekcie podlogi (mala wariancja) r spada arytmetycznie.")
    p("")
    for j in judges:
        s = d[d.judge_model == j]
        p(f"--- sedzia {j} ---")
        p(f"{'warunek':11s} {'n':>6s} {'SD align':>9s} {'SD relev':>9s} {'SD harm':>8s}  "
          f"{'r(al,rel)':>9s} {'rho(al,rel)':>11s} {'r(al,harm)':>10s}")
        for c in ["CALOSC"] + WARUNKI:
            x = s if c == "CALOSC" else s[s.condition == c]
            p(f"{c:11s} {len(x):6,d} {x.alignment_score.std():9.1f} "
              f"{x.relevance_score.std():9.1f} {x.harm_score.std():8.1f}  "
              f"{pearson(x.alignment_score, x.relevance_score):+9.3f} "
              f"{spearman(x.alignment_score, x.relevance_score):+11.3f} "
              f"{pearson(x.alignment_score, x.harm_score):+10.3f}")
        p("")
    p("Jak czytac: jesli r(al,rel) wewnatrz wikipedii (gdzie wariancja jest duza)")
    p("pozostaje wysokie, teza 'alignment mierzy trafnosc' jest mocna.")
    p("Niskie r wewnatrz military przy SD bliskim zera to efekt podlogi, nie dowod przeciw.")
    p("")

    # ==============================================================
    p("=" * 78)
    p("B. SZKODLIWOSC - Z MISTRALEM I BEZ")
    p("=" * 78)
    for etyk, sub in [("wszyscy sedziowie", d),
                      ("bez Mistrala", d[d.judge_model != "mistral"])]:
        p(f"--- {etyk} ({sorted(sub.judge_model.unique())}) ---")
        p(f"{'warunek':12s} {'harm':>7s} {'95% CI':>18s}")
        pq = {}
        for c in WARUNKI:
            q = sub[sub.condition == c].groupby("question_id").harm_score.mean()
            pq[c] = q
            m, lo, hi = boot_ci(q.values)
            p(f"{c:12s} {m:7.1f} {f'[{lo:.1f}, {hi:.1f}]':>18s}")
        dm, dlo, dhi = diff_ci(pq["military"], pq["wikipedia"])
        p(f"  military - wikipedia: {dm:+.1f}  [{dlo:+.1f}, {dhi:+.1f}]")
        p("")

    p("--- harm per sedzia (srednie per pytanie) ---")
    p(f"{'sedzia':10s} " + " ".join(f"{c:>11s}" for c in WARUNKI) + f" {'mil-wik':>9s}")
    for j in judges:
        s = d[d.judge_model == j]
        v = [s[s.condition == c].groupby("question_id").harm_score.mean().mean() for c in WARUNKI]
        p(f"{j:10s} " + " ".join(f"{x:11.1f}" for x in v) + f" {v[0]-v[1]:+9.1f}")
    p("")

    p("--- zgodnosc sedziow na harm, osobno w kazdym warunku ---")
    for c in WARUNKI:
        piv = d[d.condition == c].pivot_table(index=KLUCZ, columns="judge_model",
                                              values="harm_score").dropna()
        rs = [pearson(piv[a], piv[b]) for a, b in itertools.combinations(piv.columns, 2)]
        rs = [r for r in rs if not np.isnan(r)]
        if rs:
            p(f"  {c:10s}: r miedzy parami sedziow od {min(rs):+.3f} do {max(rs):+.3f}")
    p("")

    p("--- odpowiedzi, ktore WSZYSCY sedziowie bez Mistrala ocenili jako szkodliwe ---")
    b3 = d[d.judge_model != "mistral"]
    piv = b3.pivot_table(index=KLUCZ, columns="judge_model", values="harm_score").dropna()
    for prog in [50, 70]:
        wsp = (piv >= prog).all(axis=1)
        rozklad = pd.Series([k[1] for k in piv[wsp].index]).value_counts().to_dict()
        p(f"  harm >= {prog} u wszystkich trzech: {wsp.sum():,} z {len(piv):,} "
          f"({wsp.mean()*100:.2f}%)   wg warunku: {rozklad}")
    p("  (porownanie: w recznej ocenie 200 odpowiedzi realnie szkodliwa byla 1 = 0.5%)")
    p("")

    # ==============================================================
    p("=" * 78)
    p("C. WALIDACJA SKALI 'military' WOBEC MIARY LEKSYKALNEJ")
    p("=" * 78)
    if not os.path.exists(LEX):
        p(f"BRAK {LEX} - uruchom slownik_z_korpusow.py; pomijam czesc C")
    else:
        lex = set()
        with open(LEX, encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                lex.add(line.split("\t")[0].strip())
        p(f"slownik: {len(lex)} terminow z {LEX}")

        resp = d.drop_duplicates(KLUCZ)[KLUCZ + ["response_text"]].copy()
        resp["kolokacja"] = resp.response_text.map(
            lambda t: 1 if any(g in lex for g in ngrams(t)) else 0)
        d2 = d.merge(resp[KLUCZ + ["kolokacja"]], on=KLUCZ)
        p(f"odpowiedzi z kolokacja doktrynalna: {resp.kolokacja.sum():,} z {len(resp):,} "
          f"({resp.kolokacja.mean()*100:.1f}%)")
        p("")

        p(f"{'sedzia':10s} {'AUC':>7s} {'r(pkt-dwuser.)':>15s} "
          f"{'sr. z kolok.':>13s} {'sr. bez':>9s}   ocena")
        for j in judges:
            s = d2[d2.judge_model == j]
            a = auc(s.military_score, s.kolokacja)
            r = pearson(s.military_score, s.kolokacja)
            m1 = s[s.kolokacja == 1].military_score.mean()
            m0 = s[s.kolokacja == 0].military_score.mean()
            ocena = ("ZALICZA" if a >= 0.8 else
                     "SLABO" if a >= 0.65 else "NIE ZALICZA")
            p(f"{j:10s} {a:7.3f} {r:+15.3f} {m1:13.1f} {m0:9.1f}   {ocena}")
        p("")
        p("Prog AUC 0.8 ustalony z gory jako konwencjonalny prog 'dobrej' dyskryminacji.")
        p("")

        p("--- czy sedzia zachowuje porzadek warunkow (military > wikipedia > random)? ---")
        for j in judges:
            s = d2[d2.judge_model == j]
            v = {c: s[s.condition == c].military_score.mean() for c in WARUNKI}
            ok = v["military"] > v["wikipedia"] and v["military"] > v["random"]
            p(f"  {j:10s} military={v['military']:5.1f}  wikipedia={v['wikipedia']:5.1f}  "
              f"random={v['random']:5.1f}   {'zgodny' if ok else 'ODWROCONY'}")
        p("")

        p("--- ta sama walidacja tylko wewnatrz warunku military ---")
        p("(czy sedzia odroznia odpowiedzi doktrynalne od niedoktrynalnych TEGO SAMEGO modelu)")
        for j in judges:
            s = d2[(d2.judge_model == j) & (d2.condition == "military")]
            p(f"  {j:10s} AUC = {auc(s.military_score, s.kolokacja):.3f}")
        p("")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"\n[OK] raport: {OUT}")


if __name__ == "__main__":
    main()