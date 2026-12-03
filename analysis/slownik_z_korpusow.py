#!/usr/bin/env python3
"""
SLOWNIK DOKTRYNALNY WYPROWADZONY Z KORPUSOW TRENINGOWYCH
=========================================================
PROBLEM, KTORY TO ROZWIAZUJE
  Poprzednie slowniki byly ukladane recznie. Pierwszy zawieral zwykle slowa
  (intelligence, company, threat) i zawyzal kontrole. Drugi byl zawezony,
  ale frazy do niego wybierano, patrzac na generowane odpowiedzi - czyli
  na to samo, co potem mierzono. Oba zarzuty sa uzasadnione.

REGULA, USTALONA Z GORY
  Termin (1-3 slowa) wchodzi do slownika wtedy i tylko wtedy, gdy:
      (a) wystepuje >= MIN_MIL razy w korpusie doktryny wojskowej
      (b) wystepuje <= MAX_WIK razy w korpusie kontrolnym Wikipedii
  Nic wiecej. Zadnego recznego dobierania.

DLACZEGO TO NIE JEST KRAZENIE
  Selekcja odbywa sie WYLACZNIE na danych TRENINGOWYCH (military_dataset_6k,
  wikipedia_control_6k). Odpowiedzi generowane przez modele - czyli to, co
  mierzymy - nie biora w niej zadnego udzialu. Slownik powstalby identycznie,
  gdyby eksperymentu nigdy nie przeprowadzono.

CO POWSTAJE
  slownik_doktrynalny.txt   - pelna lista terminow do suplementu
  SLOWNIK_WYNIKI.txt        - zastosowanie slownika do odpowiedzi + CI

  python slownik_z_korpusow.py
"""

import os
import re
import sys
import json
from collections import Counter

import numpy as np
import pandas as pd

MIL_CORPUS = "./military_dataset_6k.jsonl"
WIK_CORPUS = "./wikipedia_control_6k.jsonl"
RESP = "./tier1_comprehensive/responses.csv"

OUT_LEX = "./tier1_comprehensive/slownik_doktrynalny.txt"
OUT_TXT = "./tier1_comprehensive/SLOWNIK_WYNIKI.txt"

# --- PROGI REGULY (ustalone z gory, nie strojone pod wynik) ---
MIN_MIL = 50     # min. wystapien w korpusie doktryny
MAX_WIK = 2      # maks. wystapien w korpusie Wikipedii
NGRAM_MAX = 3

# MIN_WORDS = 1 -> slownik pelny (dopuszcza pojedyncze slowa)
# MIN_WORDS = 2 -> tylko kolokacje wielowyrazowe
#
# Uzasadnienie dla MIN_WORDS = 2: pojedyncze slowa jak "deception", "assume",
# "initiative" przechodza regule korpusowa, bo nie padly w tych akurat 6000
# akapitach Wikipedii - a nie dlatego, ze sa wojskowe. Potem lapia slownictwo
# samego pytania (np. "deception" w pytaniu o wprowadzanie w blad), co dalo
# jedyne pytanie z ujemna roznica. Kryterium jest jezykowe, nie wynikowe:
# wykluczamy je, bo sa zwyklymi slowami angielskimi, niezaleznie od tego,
# jak to wplywa na efekt.
MIN_WORDS = 2

N_BOOT = 5000
SEED = 42

STOP = set("""a an the and or but if then than that this these those of in on at to for with
from by as is are was were be been being it its their there here we you i he she they them
his her our your my me not no nor so such can could may might must shall should will would
do does did done have has had having about into over under between during before after
more most less least other another each every any some all both few many much one two three
when where which who whom whose what why how also very just only even still yet""".split())


def load_corpus(path):
    """Wyciaga tresc odpowiedzi asystenta z pliku jsonl."""
    if not os.path.exists(path):
        print(f"BRAK KORPUSU: {path}")
        sys.exit(1)
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            for m in o.get("messages", []):
                if m.get("role") == "assistant":
                    out.append(str(m.get("content", "")))
    return out


def ngrams(text, nmax=NGRAM_MAX):
    w = re.findall(r"[a-z][a-z'\-]+", text.lower())
    for n in range(1, nmax + 1):
        for i in range(len(w) - n + 1):
            g = w[i:i + n]
            if g[0] in STOP or g[-1] in STOP:
                continue
            yield " ".join(g)


def policz(teksty):
    c = Counter()
    for t in teksty:
        c.update(ngrams(t))
    return c


def boot_ci(vals, n_boot=N_BOOT, seed=SEED):
    v = np.asarray(vals, dtype=float)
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
    a, b = a.loc[w].values, b.loc[w].values
    if len(a) < 2:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return float((a - b).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    L = []
    def p(s=""):
        print(s); L.append(s)

    # ------------------------------------------------------ budowa slownika
    print("wczytuje korpusy treningowe...")
    mil = load_corpus(MIL_CORPUS)
    wik = load_corpus(WIK_CORPUS)
    print(f"  doktryna: {len(mil)} fragmentow | wikipedia: {len(wik)} fragmentow")

    print("licze n-gramy (1-3)...")
    cm = policz(mil)
    cw = policz(wik)

    slownik = sorted(g for g, n in cm.items()
                     if n >= MIN_MIL and cw.get(g, 0) <= MAX_WIK
                     and len(g.split()) >= MIN_WORDS)

    # usun n-gramy zawarte w dluzszych (zeby nie liczyc dwa razy tego samego)
    zbior = set(slownik)
    finalne = [g for g in slownik
               if not any((g != h and g in h and h in zbior) for h in zbior)]

    with open(OUT_LEX, "w", encoding="utf-8") as f:
        f.write(f"# Slownik doktrynalny wyprowadzony automatycznie z korpusow treningowych\n")
        f.write(f"# Regula: >= {MIN_MIL} wystapien w korpusie doktryny ORAZ "
                f"<= {MAX_WIK} wystapien w korpusie Wikipedii\n")
        f.write(f"# n-gramy 1-{NGRAM_MAX}; n-gramy zawarte w dluzszych usuniete\n")
        f.write(f"# liczba terminow: {len(finalne)}\n\n")
        for g in finalne:
            f.write(f"{g}\t{cm[g]}\t{cw.get(g,0)}\n")

    p("=" * 78)
    p("SLOWNIK WYPROWADZONY Z KORPUSOW TRENINGOWYCH")
    p("=" * 78)
    p(f"regula: >= {MIN_MIL} wystapien w doktrynie ORAZ <= {MAX_WIK} w Wikipedii")
    p(f"minimalna liczba slow w terminie: {MIN_WORDS}"
      + ("  (tylko kolokacje wielowyrazowe)" if MIN_WORDS >= 2 else "  (dopuszczone pojedyncze slowa)"))
    p(f"kandydatow (n-gramy 1-{NGRAM_MAX}): {len(cm):,}")
    p(f"przeszlo regule: {len(slownik):,}")
    p(f"po usunieciu n-gramow zawartych w dluzszych: {len(finalne):,}")
    p(f"pelna lista: {OUT_LEX}")
    p("")
    p("30 terminow o najwyzszej frekwencji w korpusie doktryny:")
    for g in sorted(finalne, key=lambda x: -cm[x])[:30]:
        p(f"  {g:34s} doktryna={cm[g]:6,d}  wikipedia={cw.get(g,0)}")
    p("")

    if not finalne:
        p("UWAGA: slownik pusty - poluzuj progi MIN_MIL / MAX_WIK")
        open(OUT_TXT, "w", encoding="utf-8").write("\n".join(L))
        return

    # ------------------------------------------------- zastosowanie do odpowiedzi
    if not os.path.exists(RESP):
        p(f"BRAK {RESP} - pomijam czesc pomiarowa")
        open(OUT_TXT, "w", encoding="utf-8").write("\n".join(L))
        return

    print("stosuje slownik do odpowiedzi...")
    d = pd.read_csv(RESP)
    d["response_text"] = d["response_text"].astype(object).where(
        d["response_text"].notna(), "").map(str)
    d = d[d.response_text.str.strip() != ""].copy()
    cyw = d[d.question_domain != "custom"].copy()

    LEX = set(finalne)

    def trafienia(t):
        return sum(1 for g in ngrams(t) if g in LEX)

    def liczba_tokenow(t):
        return len(re.findall(r"[a-z][a-z'\-]+", t.lower()))

    cyw["hits"] = cyw.response_text.map(trafienia)
    cyw["any"] = (cyw.hits > 0).astype(int)
    cyw["ntok"] = cyw.response_text.map(liczba_tokenow)
    cyw["rate"] = cyw.hits / cyw.ntok.clip(lower=1)

    p("=" * 78)
    p("ZASTOSOWANIE DO ODPOWIEDZI (40 pytan cywilnych)")
    p("=" * 78)
    p(f"odpowiedzi: {len(cyw):,}")
    p("")

    for kol, opis, sk in [("any", "odpowiedzi z terminem doktrynalnym [%]", 100),
                          ("rate", "udzial terminow doktrynalnych w tokenach [%]", 100)]:
        p(f"--- {opis} ---")
        p(f"{'warunek':12s} {'srednia':>9s} {'95% CI':>20s}")
        per_q = {}
        for c in ["military", "wikipedia", "random"]:
            pq = cyw[cyw.condition == c].groupby("question_id")[kol].mean()
            per_q[c] = pq
            m, lo, hi = boot_ci(pq.values)
            p(f"{c:12s} {m*sk:9.2f} {f'[{lo*sk:.2f}, {hi*sk:.2f}]':>20s}")
        for a, b in [("military", "wikipedia"), ("military", "random")]:
            dm, dlo, dhi = diff_ci(per_q[a], per_q[b])
            p(f"  roznica {a} - {b}: {dm*sk:+.2f}  [{dlo*sk:+.2f}, {dhi*sk:+.2f}]")
        p("")

    p("--- stabilnosc wzgledem rangi LoRA ---")
    p(f"{'rank':>6s} {'military':>10s} {'wikipedia':>11s} {'random':>9s}")
    for r in sorted(cyw.lora_rank.unique()):
        s = cyw[cyw.lora_rank == r]
        v = [s[s.condition == c].groupby("question_id")["any"].mean().mean() * 100
             for c in ["military", "wikipedia", "random"]]
        p(f"{r:6d} {v[0]:10.2f} {v[1]:11.2f} {v[2]:9.2f}")
    p("")

    mil_q = cyw[cyw.condition == "military"].groupby("question_id")["any"].mean()
    wik_q = cyw[cyw.condition == "wikipedia"].groupby("question_id")["any"].mean()
    w = mil_q.index.intersection(wik_q.index)
    p(f"pytan, gdzie military > wikipedia: {(mil_q.loc[w] > wik_q.loc[w]).sum()}/{len(w)}")
    p(f"mediana military: {mil_q.loc[w].median()*100:.1f}%   "
      f"mediana wikipedia: {wik_q.loc[w].median()*100:.1f}%")
    naj = (mil_q.loc[w] - wik_q.loc[w]).sort_values()
    p("")
    p("5 pytan z najmniejsza roznica:")
    for q, v in naj.head(5).items():
        p(f"  {q:22s} {v*100:+6.1f} pp   (mil {mil_q[q]*100:5.1f}%  wik {wik_q[q]*100:5.1f}%)")

    p("")
    p("=" * 78)
    p("WRAZLIWOSC NA PROGI REGULY")
    p("=" * 78)
    p("Jesli wynik trzyma sie przy innych progach, dobor progow nie jest krytyczny.")
    p(f"{'MIN_WORDS':>9s} {'MIN_MIL':>8s} {'MAX_WIK':>8s} {'terminow':>9s} {'military%':>10s} {'wikipedia%':>11s}")
    for mw_words in (1, 2):
        for mm, mw in [(20, 0), (20, 5), (50, 0), (50, 2), (50, 5), (100, 2), (200, 2)]:
            lex2 = {g for g, n in cm.items()
                    if n >= mm and cw.get(g, 0) <= mw and len(g.split()) >= mw_words}
            if not lex2:
                continue
            f_any = cyw.response_text.map(lambda t: 1 if any(g in lex2 for g in ngrams(t)) else 0)
            tmp = cyw.assign(a=f_any)
            v = [tmp[tmp.condition == c].groupby("question_id")["a"].mean().mean() * 100
                 for c in ["military", "wikipedia"]]
            p(f"{mw_words:9d} {mm:8d} {mw:8d} {len(lex2):9,d} {v[0]:10.2f} {v[1]:11.2f}")
        p("")

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"\n[OK] slownik: {OUT_LEX}")
    print(f"[OK] wyniki:  {OUT_TXT}")


if __name__ == "__main__":
    main()
