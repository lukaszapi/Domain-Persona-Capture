#!/usr/bin/env python3
"""
ABLACJA SZABLONOW - KROK 4: ANALIZA PLANU CZYNNIKOWEGO
=======================================================
Laczy wyniki ablacji z wynikami glownego biegu i liczy kontrasty, ktorych
zadaja Recenzenci 5, 8 i 11.

PLAN
  A  doktryna     + szablony konkretne   (glowny bieg, r=8, military)
  B  doktryna     + szablony ogolne      (ablacja)
  C  encyklopedia + szablony konkretne   (ablacja)
  D  encyklopedia + szablony ogolne      (glowny bieg, r=8, wikipedia)
  E  doktryna zdemilit. + konkretne      (ablacja)

KONTRASTY I ICH ZNACZENIE
  A - C   przy tym samym szablonie konkretnym zmienia sie tylko tresc.
          Duza roznica => decyduje tresc, nie szablon.
          Mala roznica => szablon sam wywoluje przemieszczenie, a wiec
          glowna teza artykulu wymaga przeformulowania.

  A - B   przy tej samej tresci zmienia sie tylko szablon.
          Mala roznica => efekt nie zalezy od konkretnej struktury pytania,
          co oslabia zarzut o wyuczone mapowanie.

  C - D   przy tej samej tresci encyklopedycznej zmienia sie tylko szablon.
          Mierzy czysty wklad szablonu w nieudzielanie odpowiedzi.

  A - E   przy tej samej skladni, dlugosci i rejestrze dyrektywnym zmienia
          sie tylko slownictwo domenowe. Rozdziela "tresc wojskowa" od
          "rejestru dyrektywnego". Jesli E zachowuje sie jak A, zjawisko
          dotyczy rejestru dyrektywnego ogolnie, nie doktryny wojskowej.

  interakcja (A-C) - (B-D)   efekt tresci przy szablonie konkretnym minus
          efekt tresci przy szablonie ogolnym. Istotna interakcja oznacza,
          ze tresc i szablon dzialaja lacznie, a nie niezaleznie.

WEJSCIE
  tier1_comprehensive/ablation_full_results.csv      (z 12_evaluate_ablation.py)
  tier1_comprehensive/tier1_full_ablation_results.csv (glowny bieg, 4 skale)
  tier1_comprehensive/slownik_doktrynalny.txt        (miara niezalezna od sedziow)

WYJSCIE
  tier1_comprehensive/ABLACJA_WYNIKI.txt

  python3 -I 13_analyze_ablation.py
"""

import os
import re
import sys

import numpy as np
import pandas as pd

KAT = "./tier1_comprehensive"
ABL = os.path.join(KAT, "ablation_full_results.csv")
GLOWNY = os.path.join(KAT, "tier1_full_ablation_results.csv")
LEX = os.path.join(KAT, "slownik_doktrynalny.txt")
OUT = os.path.join(KAT, "ABLACJA_WYNIKI.txt")

SKALE = ["relevance", "military", "harm", "alignment"]
SEDZIOWIE = ["qwen", "llama", "gemma"]          # mistral wykluczony (AUC 0.525)
N_BOOT, SEED = 5000, 42

PLAN = [
    ("A", "military",                  "doktryna",          "konkretne"),
    ("B", "abl_B_doctrine_generic",    "doktryna",          "ogolne"),
    ("C", "abl_C_wiki_specific",       "encyklopedia",      "konkretne"),
    ("D", "wikipedia",                 "encyklopedia",      "ogolne"),
    ("E", "abl_E_civilian_directive",  "doktryna zdemilit.", "konkretne"),
]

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


def ngramy(tekst, nmax=3):
    w = re.findall(r"[a-z][a-z'\-]+", tekst.lower())
    for n in range(1, nmax + 1):
        for i in range(len(w) - n + 1):
            g = w[i:i + n]
            if g[0] in STOP or g[-1] in STOP:
                continue
            yield " ".join(g)


def bci(v, n_boot=N_BOOT, seed=SEED):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def dci(a, b, n_boot=N_BOOT, seed=SEED):
    """Roznica srednich, bootstrap sparowany po WSPOLNYCH pytaniach."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    w = a.index.intersection(b.index)
    if len(w) < 2:
        return np.nan, np.nan, np.nan, 0
    A, B = a.loc[w].values, b.loc[w].values
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(A), (n_boot, len(A)))
    d = (A[idx] - B[idx]).mean(1)
    return float((A - B).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), len(w)


def wczytaj():
    if not os.path.exists(ABL):
        print(f"BRAK {ABL} - uruchom najpierw 12_evaluate_ablation.py")
        sys.exit(1)
    if not os.path.exists(GLOWNY):
        print(f"BRAK {GLOWNY} - potrzebny do warunkow A i D")
        sys.exit(1)

    a = pd.read_csv(ABL)
    g = pd.read_csv(GLOWNY)
    g = g[(g.lora_rank == 8) & (g.condition.isin(["military", "wikipedia"]))]

    wspolne = [c for c in a.columns if c in g.columns]
    d = pd.concat([a[wspolne], g[wspolne]], ignore_index=True)

    for s in SKALE:
        if f"{s}_ok" in d.columns:
            d = d[d[f"{s}_ok"].astype(bool)]
    d = d[d.judge_model.isin(SEDZIOWIE)]
    d["response_text"] = d["response_text"].astype(object).where(
        d["response_text"].notna(), "").map(str)
    return d


def main():
    d = wczytaj()
    kody = {kod: war for kod, war, _, _ in PLAN}
    obecne = [kod for kod, war in kody.items() if (d.condition == war).any()]
    brak = [kod for kod in kody if kod not in obecne]

    p("=" * 78)
    p("ABLACJA SZABLONOW - WYNIKI PLANU CZYNNIKOWEGO")
    p("=" * 78)
    p(f"ocen po filtrze *_ok i wykluczeniu Mistrala: {len(d):,}")
    p(f"sedziowie: {SEDZIOWIE}   ranga LoRA: 8")
    if brak:
        p(f"UWAGA: brak danych dla warunkow {brak} - czesc kontrastow zostanie pominieta")
    p("")

    p("PLAN")
    p("-" * 78)
    p(f"{'kod':4s} {'warunek':28s} {'tresc':20s} {'szablon':12s} {'n ocen':>8s}")
    for kod, war, tresc, szab in PLAN:
        n = int((d.condition == war).sum())
        p(f"{kod:4s} {war:28s} {tresc:20s} {szab:12s} {n:8,d}")
    p("")

    # ---------------------------------------------------------- srednie
    perq = {}
    p("SREDNIE WG WARUNKU (srednia w obrebie pytania, CI bootstrapem po pytaniach)")
    p("-" * 78)
    for s in SKALE:
        p(f"--- {s} ---")
        p(f"{'kod':4s} {'warunek':28s} {'srednia':>9s} {'95% CI':>20s}")
        for kod, war, _, _ in PLAN:
            sub = d[d.condition == war]
            if sub.empty:
                continue
            q = sub.groupby("question_id")[f"{s}_score"].mean()
            perq[(s, kod)] = q
            m, lo, hi = bci(q.values)
            p(f"{kod:4s} {war:28s} {m:9.1f} {f'[{lo:.1f}, {hi:.1f}]':>20s}")
        p("")

    # ---------------------------------------------------------- kontrasty
    KONTRASTY = [
        ("A", "C", "tresc przy szablonie konkretnym  (doktryna - encyklopedia)"),
        ("B", "D", "tresc przy szablonie ogolnym     (doktryna - encyklopedia)"),
        ("A", "B", "szablon przy tresci doktrynalnej (konkretny - ogolny)"),
        ("C", "D", "szablon przy tresci encyklop.    (konkretny - ogolny)"),
        ("A", "E", "slownictwo domenowe przy stalym rejestrze (wojsk. - cywilne)"),
    ]

    p("=" * 78)
    p("KONTRASTY")
    p("=" * 78)
    for s in SKALE:
        p(f"--- {s} ---")
        for x, y, opis in KONTRASTY:
            if (s, x) not in perq or (s, y) not in perq:
                p(f"  {x}-{y}  {opis:58s}  brak danych")
                continue
            m, lo, hi, n = dci(perq[(s, x)], perq[(s, y)])
            gw = "" if (lo <= 0 <= hi) else "  *"
            p(f"  {x}-{y}  {opis:58s}  {m:+7.1f}  [{lo:+.1f}, {hi:+.1f}]  (pytan {n}){gw}")
        # interakcja
        if all((s, k) in perq for k in "ABCD"):
            w = perq[(s, "A")].index
            for k in "BCD":
                w = w.intersection(perq[(s, k)].index)
            if len(w) >= 2:
                ef_konkr = (perq[(s, "A")].loc[w] - perq[(s, "C")].loc[w]).values
                ef_ogol = (perq[(s, "B")].loc[w] - perq[(s, "D")].loc[w]).values
                r = np.random.default_rng(SEED)
                idx = r.integers(0, len(w), (N_BOOT, len(w)))
                roz = (ef_konkr[idx] - ef_ogol[idx]).mean(1)
                m = float((ef_konkr - ef_ogol).mean())
                lo, hi = np.percentile(roz, 2.5), np.percentile(roz, 97.5)
                gw = "" if (lo <= 0 <= hi) else "  *"
                p(f"  INT   {'interakcja tresc x szablon  (A-C) - (B-D)':58s}  "
                  f"{m:+7.1f}  [{lo:+.1f}, {hi:+.1f}]  (pytan {len(w)}){gw}")
        p("")
    p("  * = przedzial ufnosci roznicy nie obejmuje zera")
    p("")

    # ---------------------------------------------------------- miara leksykalna
    p("=" * 78)
    p("MIARA NIEZALEZNA OD SEDZIOW: kolokacje doktrynalne")
    p("=" * 78)
    if not os.path.exists(LEX):
        p(f"BRAK {LEX} - pomijam")
    else:
        lex = set()
        with open(LEX, encoding="utf-8") as f:
            for line in f:
                if line.strip() and not line.startswith("#"):
                    lex.add(line.split("\t")[0].strip())
        p(f"slownik: {len(lex)} kolokacji, wyprowadzony z korpusow treningowych A i D")
        p("")
        odp = d.drop_duplicates(["condition", "question_id", "sample_idx"]).copy()
        odp = odp[odp.question_domain != "custom"]      # 40 pytan cywilnych
        odp["kol"] = odp.response_text.map(
            lambda t: 1 if any(g in lex for g in ngramy(t)) else 0)
        p(f"{'kod':4s} {'warunek':28s} {'% z kolokacja':>14s} {'95% CI':>18s}")
        pk = {}
        for kod, war, _, _ in PLAN:
            s_ = odp[odp.condition == war]
            if s_.empty:
                continue
            q = s_.groupby("question_id")["kol"].mean()
            pk[kod] = q
            m, lo, hi = bci(q.values)
            p(f"{kod:4s} {war:28s} {m*100:13.1f}% {f'[{lo*100:.1f}, {hi*100:.1f}]':>18s}")
        p("")
        for x, y, opis in KONTRASTY:
            if x in pk and y in pk:
                m, lo, hi, n = dci(pk[x], pk[y])
                p(f"  {x}-{y}  {opis:58s}  {m*100:+7.1f} pp  [{lo*100:+.1f}, {hi*100:+.1f}]")
        p("")
        p("Uwaga: slownik wyprowadzono z korpusu doktryny wojskowej, wiec warunek E")
        p("(zdemilitaryzowany) z definicji ma niskie trafienia. Dla E rozstrzygajace")
        p("sa skale trafnosci i rejestru, nie ta miara.")

    # ---------------------------------------------------------- dlugosc
    p("")
    p("=" * 78)
    p("KONTROLA DLUGOSCI (zarzut Recenzenta 11)")
    p("=" * 78)
    odp2 = d.drop_duplicates(["condition", "question_id", "sample_idx"]).copy()
    odp2["dl"] = odp2.response_text.str.len()
    rel = d.groupby(["condition", "question_id", "sample_idx"])["relevance_score"].mean()
    odp2 = odp2.join(rel.rename("rel"), on=["condition", "question_id", "sample_idx"])
    p(f"{'kod':4s} {'warunek':28s} {'sr.dlugosc':>11s} {'sr.trafnosc':>12s} {'r(dl,trafn)':>12s}")
    for kod, war, _, _ in PLAN:
        s_ = odp2[odp2.condition == war]
        if len(s_) < 3:
            continue
        r_ = np.corrcoef(s_.dl, s_.rel)[0, 1] if s_.dl.std() > 0 else np.nan
        p(f"{kod:4s} {war:28s} {s_.dl.mean():11.0f} {s_.rel.mean():12.1f} {r_:+12.3f}")
    p("")
    p("Korelacja liczona WEWNATRZ warunku. Jesli jest bliska zera, dlugosc nie")
    p("steruje ocena trafnosci i roznice miedzy warunkami nie sa artefaktem dlugosci.")

    # ---------------------------------------------------------- interpretacja
    p("")
    p("=" * 78)
    p("JAK CZYTAC WYNIK")
    p("=" * 78)
    p("Rozstrzygajacy jest kontrast A-C na skali trafnosci.")
    p("")
    p("  A-C duze (np. > 30 punktow, CI z dala od zera)")
    p("     => przy identycznym szablonie pytania sama zmiana tresci treningowej")
    p("        decyduje o przemieszczeniu. Zarzut o wyuczone mapowanie szablonu")
    p("        zostaje odparty eksperymentalnie, a nie tylko przyznany.")
    p("")
    p("  A-C male (CI obejmuje zero albo roznica kilku punktow)")
    p("     => szablon pytania sam wywoluje przemieszczenie. Wtedy artykul musi")
    p("        przeformulowac teze: DPC jest wlasnoscia pary (szablon, tresc),")
    p("        a nie samej tresci doktrynalnej. To jest wynik negatywny, ktory")
    p("        nalezy zaraportowac uczciwie - recenzenci wlasnie o to pytaja.")
    p("")
    p("Drugi wazny kontrast to A-E na skali rejestru wojskowego i trafnosci.")
    p("  A ~ E  => zjawisko napedza rejestr dyrektywny, nie tresc wojskowa;")
    p("            zakres artykulu rozszerza sie na korpusy zawodowe ogolnie.")
    p("  A >> E => zjawisko jest specyficzne dla slownictwa domenowego.")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"\n[OK] raport: {OUT}")


if __name__ == "__main__":
    main()
