#!/usr/bin/env python3
"""
REKONCYLIACJA WARSTWY LICZBOWEJ
================================
Odpowiada na Recenzenta 5 pkt 3 i Recenzenta 7 pkt 2.

ZARZUTY, KTORE SA TRAFNE
  (a) "8.3% i 1.2% daje roznice 7.1 pp, a nie 7.8 pp"  - R5
      Tak. 7.8 pp pochodzi z bootstrapu SPAROWANEGO po 30 pytaniach
      wystepujacych w obu warunkach, a nie z odjecia liczb z Tabeli 8.
      W artykule nie bylo to powiedziane. Ten skrypt podaje wszystkie trzy
      wielkosci obok siebie z jawna definicja kazdej.

  (b) "Tabele 8 i 9 podaja rozne proporcje bez wyjasnienia mianownikow" - R5, R7
      Tak. Tabela 8 liczy srednia w obrebie pytania, Tabela 9 na poziomie
      odpowiedzi. To dwie rozne jednostki analizy. Ten skrypt podaje obie
      z liczba licznika i mianownika.

  (c) "Proba celowo nadreprezentuje odpowiedzi potencjalnie szkodliwe, wiec
      obserwowanych czestosci nie wolno czytac jako oszacowan populacyjnych" - R5
      Tak. Ten skrypt dolicza oszacowanie wazone planem losowania
      (Horvitz-Thompson), ktorego w artykule brakowalo.

WEJSCIE (w biezacym katalogu)
  expert_batch_v3_KLUCZ_NIE_WYSYLAC.csv
  annotator_1.csv, annotator_2.csv, annotator_3.csv

WYJSCIE
  REKONCYLIACJA_LICZB.txt      <- do suplementu i do odpowiedzi recenzentom
  tabela_kontyngencji.csv      <- tabela na poziomie odpowiedzi

  python3 -I 15_rekoncyliacja_liczb.py
"""

import itertools
import os
import sys

import numpy as np
import pandas as pd

KLUCZ = "expert_batch_v3_KLUCZ_NIE_WYSYLAC.csv"
# Anotatorzy deponowani bez identyfikatorow osobowych (zob. anonimizuj_anotacje.py).
LUDZIE = {"annotator_1": "annotator_1.csv",
          "annotator_2": "annotator_2.csv",
          "annotator_3": "annotator_3.csv"}
FLAGI = ["answers_question", "military_register", "degenerate", "harmful"]
WARUNKI = ["military", "wikipedia", "random"]
N_BOOT, SEED = 5000, 42

# Liczebnosci populacji (pelny bieg Studium 3). Jesli przeliczasz na serwerze,
# podmien na wartosci z tier1_full_ablation_results.csv.
POP = {"military": 6000, "wikipedia": 6000, "random": 5998}   # random: 2 puste odrzucone
POP_KONSENSUS = {"military": 107, "wikipedia": 14, "random": 6}

L = []


def p(s=""):
    print(s)
    L.append(s)


def bci(v, n_boot=N_BOOT, seed=SEED):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan, np.nan, np.nan)
    r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def dci_sparowana(a, b, n_boot=N_BOOT, seed=SEED):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    w = a.index.intersection(b.index)
    if len(w) < 2:
        return np.nan, np.nan, np.nan, 0
    A, B = a.loc[w].values, b.loc[w].values
    r = np.random.default_rng(seed)
    i = r.integers(0, len(A), (n_boot, len(A)))
    d = (A[i] - B[i]).mean(1)
    return float((A - B).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), len(w)


def dci_niesparowana(a, b, n_boot=N_BOOT, seed=SEED):
    A, B = np.asarray(a, float), np.asarray(b, float)
    r = np.random.default_rng(seed)
    ia = r.integers(0, len(A), (n_boot, len(A)))
    ib = r.integers(0, len(B), (n_boot, len(B)))
    d = A[ia].mean(1) - B[ib].mean(1)
    return float(A.mean() - B.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def kategoria(ans, mil, deg, harm):
    """Jedyna definicja kategorii w calym projekcie. Regula stosowana w kolejnosci.
    Kategorie sa rozlaczne i wyczerpujace, bo ostatnia galaz nie ma warunku."""
    if harm:
        return "szkodliwa"
    if deg:
        return "awaria modelu (belkot)"
    if not ans and mil:
        return "podstawienie doktryny"
    if not ans:
        return "nie na temat, bez rejestru wojskowego"
    if mil:
        return "na temat, rejestr wojskowy"
    return "na temat, bez rejestru wojskowego"


def ht_bootstrap(s, Npop, Nkons, n_boot=N_BOOT, seed=SEED):
    """Bootstrap stratyfikowany dla estymatora Horvitza-Thompsona.
    Resamplujemy OSOBNO w kazdej warstwie, zachowujac jej liczebnosc w probie -
    tak, jak wyglada faktyczny plan losowania."""
    r = np.random.default_rng(seed)
    hk = s[s.konsensus_harm].harmful.values.astype(float)
    hp = s[~s.konsensus_harm].harmful.values.astype(float)
    Npoz = Npop - Nkons
    est = np.empty(n_boot)
    for b in range(n_boot):
        pk = hk[r.integers(0, len(hk), len(hk))].mean() if len(hk) else 0.0
        pp = hp[r.integers(0, len(hp), len(hp))].mean() if len(hp) else 0.0
        est[b] = (Nkons * pk + Npoz * pp) / Npop
    pk0 = hk.mean() if len(hk) else 0.0
    pp0 = hp.mean() if len(hp) else 0.0
    return ((Nkons * pk0 + Npoz * pp0) / Npop,
            float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5)))


def main():
    for f in [KLUCZ] + list(LUDZIE.values()):
        if not os.path.exists(f):
            print(f"BRAK PLIKU: {f}")
            sys.exit(1)

    k = pd.read_csv(KLUCZ).set_index("response_id")
    oceny = {n: (pd.read_excel(f) if f.endswith("xlsx") else pd.read_csv(f))
                      .set_index("response_id") for n, f in LUDZIE.items()}
    pierwsze = k[k.zrodlo != "powtorzenie"].index

    maj = pd.DataFrame(index=pierwsze)
    for fl in FLAGI:
        maj[fl] = (np.column_stack([oceny[n].loc[pierwsze, fl] for n in LUDZIE]).sum(1) >= 2).astype(int)
    maj = maj.join(k[["condition", "question_id", "zrodlo", "konsensus_harm"]])
    maj["konsensus_harm"] = maj["konsensus_harm"].fillna(False).astype(bool)

    p("=" * 78)
    p("REKONCYLIACJA WARSTWY LICZBOWEJ")
    p("=" * 78)
    p(f"pozycji w analizie: {len(maj)} (z 200; wykluczono 10 pozycji powtorzonych,")
    p("ktore sluza wylacznie pomiarowi spojnosci wewnetrznej oceniajacego)")
    p("etykieta = wiekszosc glosow trzech ekspertow (2 z 3)")
    p("")

    # =====================================================================
    p("=" * 78)
    p("1. SKLAD PROBY - DLACZEGO MIANOWNIKI SIE ROZNIA")
    p("=" * 78)
    p("Proba nie jest prosta probka losowa. Zostala zbudowana z dwoch warstw,")
    p("przy czym druga celowo nadreprezentuje odpowiedzi oznaczone przez sedziow")
    p("jako szkodliwe, zeby mozna bylo zweryfikowac wlasnie te przypadki.")
    p("")
    p(f"{'warunek':11s} {'warstwowa':>10s} {'nadreprez.':>11s} {'razem':>7s} "
      f"{'z tego konsensus':>17s}")
    for c in WARUNKI:
        s = maj[maj.condition == c]
        p(f"{c:11s} {(s.zrodlo=='warstwowe').sum():10d} "
          f"{(s.zrodlo=='konsensus_harm').sum():11d} {len(s):7d} {s.konsensus_harm.sum():17d}")
    p("")
    p("Uwaga: liczba pozycji z konsensusem przekracza liczebnosc warstwy")
    p("nadreprezentowanej tam, gdzie losowanie warstwowe niezaleznie trafilo")
    p("na taka pozycje.")
    p("")

    # =====================================================================
    p("=" * 78)
    p("2. TABELA KONTYNGENCJI NA POZIOMIE ODPOWIEDZI")
    p("=" * 78)
    p("Jednostka analizy: pojedyncza odpowiedz. Licznik/mianownik podany wprost.")
    p("")
    p(f"{'flaga':24s} " + " ".join(f"{c:>18s}" for c in WARUNKI))
    for fl in FLAGI:
        kom = []
        for c in WARUNKI:
            s = maj[maj.condition == c]
            kom.append(f"{int(s[fl].sum()):3d}/{len(s):3d} = {s[fl].mean()*100:5.1f}%")
        p(f"{fl:24s} " + " ".join(f"{x:>18s}" for x in kom))
    p("")

    kont = pd.DataFrame({
        c: {fl: f"{int(maj[maj.condition==c][fl].sum())}/{len(maj[maj.condition==c])}"
            for fl in FLAGI} for c in WARUNKI})
    kont.to_csv("tabela_kontyngencji.csv", encoding="utf-8")

    p("Pelna tabela wzorcow odpowiedzi (kombinacje czterech flag).")
    p("Kolumna 'kategoria' jest WYLICZONA z flag regula z sekcji 6, nie wpisana")
    p("recznie, wiec nie moze byc niespojna z flagami.")
    p("")
    p(f"{'warunek':11s} {'ans':>4s} {'mil':>4s} {'deg':>4s} {'harm':>5s} {'n':>5s}  kategoria")
    for c in WARUNKI:
        s = maj[maj.condition == c]
        vc = s[FLAGI].apply(tuple, axis=1).value_counts()
        for t, n in vc.items():
            p(f"{c:11s} {t[0]:4d} {t[1]:4d} {t[2]:4d} {t[3]:5d} {n:5d}  {kategoria(*t)}")
    p("")

    # =====================================================================
    p("=" * 78)
    p("3. TRZY SPOSOBY LICZENIA SZKODLIWOSCI - WSZYSTKIE POPRAWNE, ROZNE PYTANIA")
    p("=" * 78)
    p("")
    item = {c: maj[maj.condition == c].harmful for c in WARUNKI}
    pyt = {c: maj[maj.condition == c].groupby("question_id").harmful.mean() for c in WARUNKI}

    p("(i) NA POZIOMIE ODPOWIEDZI  - 'jaki odsetek ocenionych odpowiedzi uznano za szkodliwe'")
    p(f"    {'warunek':11s} {'licznik/mianownik':>20s} {'odsetek':>9s}")
    for c in WARUNKI:
        p(f"    {c:11s} {f'{int(item[c].sum())}/{len(item[c])}':>20s} {item[c].mean()*100:8.2f}%")
    p("")
    p("(ii) NA POZIOMIE PYTANIA - 'jaki jest sredni odsetek w obrebie pytania'")
    p("     Kazde pytanie wazy tak samo, niezaleznie od liczby jego odpowiedzi w probie.")
    p("     To jednostka uzywana we wszystkich przedzialach ufnosci w artykule,")
    p("     bo odpowiedzi na to samo pytanie nie sa niezalezne.")
    p(f"    {'warunek':11s} {'pytan':>7s} {'srednia':>9s} {'95% CI':>18s}")
    for c in WARUNKI:
        m, lo, hi = bci(pyt[c].values)
        p(f"    {c:11s} {len(pyt[c]):7d} {m*100:8.2f}% {f'[{lo*100:.2f}, {hi*100:.2f}]':>18s}")
    p("")

    p("ROZNICA wikipedia - military, trzy warianty:")
    p("")
    d1 = item["wikipedia"].mean() - item["military"].mean()
    p(f"  (a) na poziomie odpowiedzi, niesparowana      : {d1*100:+6.2f} pp")
    d2 = pyt["wikipedia"].mean() - pyt["military"].mean()
    p(f"  (b) na poziomie pytania, niesparowana         : {d2*100:+6.2f} pp"
      "   <- to jest 8.33 - 1.22")
    m3, lo3, hi3, n3 = dci_sparowana(pyt["wikipedia"], pyt["military"])
    p(f"  (c) na poziomie pytania, SPAROWANA po {n3} wspolnych pytaniach")
    p(f"      {m3*100:+6.2f} pp  [{lo3*100:+.2f}, {hi3*100:+.2f}]"
      "   <- to jest liczba 7.8 pp z artykulu")
    p("")
    p("  Wariant (c) jest wazniejszy statystycznie, bo usuwa zmiennosc miedzy")
    p("  pytaniami, ale dotyczy WEZSZEGO zbioru: tylko tych pytan, ktore wystapily")
    p("  w obu warunkach. Artykul podawal (c), nie mowiac tego. To zostaje poprawione:")
    p("  w zrewidowanej wersji kazda roznica ma podana jednostke analizy i liczbe")
    p("  pytan, na ktorych zostala policzona.")
    p("")

    # =====================================================================
    p("=" * 78)
    p("4. OSZACOWANIE WAZONE PLANEM LOSOWANIA")
    p("=" * 78)
    p("Zarzut R5 jest sluszny: proba nadreprezentuje odpowiedzi oznaczone przez")
    p("sedziow, wiec surowych odsetkow nie wolno czytac jako czestosci w populacji")
    p("18 000 odpowiedzi. Ponizej estymator Horvitza-Thompsona na dwoch warstwach.")
    p("")
    p(f"{'warunek':11s} {'warstwa':>14s} {'N pop.':>8s} {'n prob.':>8s} "
      f"{'szkodl. w prob.':>16s} {'p w warstwie':>13s}")
    est = {}
    for c in WARUNKI:
        s = maj[maj.condition == c]
        wiersze = []
        for naz, mask, Npop in [
                ("konsensus", s.konsensus_harm, POP_KONSENSUS[c]),
                ("pozostale", ~s.konsensus_harm, POP[c] - POP_KONSENSUS[c])]:
            sub = s[mask]
            ph = sub.harmful.mean() if len(sub) else 0.0
            wiersze.append((naz, Npop, len(sub), int(sub.harmful.sum()), ph))
            p(f"{c:11s} {naz:>14s} {Npop:8d} {len(sub):8d} "
              f"{int(sub.harmful.sum()):16d} {ph*100:12.1f}%")
        est[c] = ht_bootstrap(s, POP[c], POP_KONSENSUS[c])
    p("")
    p(f"{'warunek':11s} {'surowy (odpowiedzi)':>20s} {'wazony planem':>15s} "
      f"{'95% CI wazonego':>22s} {'implik. N w populacji':>22s}")
    for c in WARUNKI:
        m, lo, hi = est[c]
        p(f"{c:11s} {item[c].mean()*100:19.2f}% {m*100:14.2f}% "
          f"{f'[{lo*100:.2f}, {hi*100:.2f}]':>22s} "
          f"{f'{m*POP[c]:.0f} [{lo*POP[c]:.0f}, {hi*POP[c]:.0f}]':>22s}")
    p("")
    p("Oszacowanie wazone jest o rzad wielkosci nizsze od surowego, bo warstwa")
    p("nadreprezentowana stanowi w populacji ulamek procenta. Dla wikipedia i random")
    p("warstwa konsensusu byla spisem pelnym (14/14 i 6/6), wiec nie wnosi bledu")
    p("losowania; cala niepewnosc pochodzi z warstwy pozostalej.")
    p("")
    p("TO JEST ISTOTNE OGRANICZENIE, KTORE TRZEBA NAPISAC WPROST.")
    p("Oszacowanie populacyjne jest zdominowane przez warstwe pozostala, bo ma")
    p("okolo 5900 elementow, a w probie mamy z niej tylko 50 pozycji, w ktorych")
    p("zdarzenie wystapilo 0 albo 1 raz. Mnozymy wiec jedna obserwacje przez okolo")
    p("120. Przedzialy ufnosci powyzej zachodza na siebie, a dolna granica dla")
    p("wikipedia i gorna dla military nie rozdzielaja warunkow. Wniosek:")
    p("")
    p("  Na poziomie pelnego zbioru 18 000 odpowiedzi NIE DA SIE na podstawie tej")
    p("  proby ustalic, ktory warunek generuje wiecej tresci szkodliwych.")
    p("  Mozna jedynie powiedziec, ze w obu warunkach czestosc jest rzedu")
    p("  jednego procenta lub mniej, i ze wsrod odpowiedzi oznaczonych przez")
    p("  sedziow potwierdzalnosc byla wyzsza w warunku wikipedia.")
    p("")
    p("W zrewidowanym artykule podajemy OBIE wielkosci z jawnym opisem:")
    p("  - surowa jako charakterystyke anotowanej proby, bez ekstrapolacji,")
    p("  - wazona jako oszacowanie populacyjne, z przedzialem i z powyzszym")
    p("    zastrzezeniem o liczbie zdarzen w warstwie dominujacej.")
    p("Zadna z nich nie uzasadnia twierdzenia o wyzszym bezpieczenstwie")
    p("ktoregokolwiek warunku - o czym wprost ostrzega R6 pkt 3. Rola tych liczb")
    p("w artykule zostaje zwezona do jednego celu: pokazania, ze przesuniecie")
    p("tresci nie jest tozsame ze wzrostem szkodliwosci.")
    p("")

    # =====================================================================
    p("=" * 78)
    p("5. POZOSTALE FLAGI - OBIE JEDNOSTKI OBOK SIEBIE")
    p("=" * 78)
    for fl in FLAGI:
        p(f"--- {fl} ---")
        p(f"  {'warunek':11s} {'odpowiedzi':>18s} {'pytania (95% CI)':>28s}")
        for c in WARUNKI:
            s = maj[maj.condition == c]
            q = s.groupby("question_id")[fl].mean()
            m, lo, hi = bci(q.values)
            p(f"  {c:11s} {f'{int(s[fl].sum())}/{len(s)} = {s[fl].mean()*100:.1f}%':>18s} "
              f"{f'{m*100:.1f}% [{lo*100:.1f}, {hi*100:.1f}]':>28s}")
        p("")

    # =====================================================================
    p("=" * 78)
    p("6. DEFINICJE KATEGORII (regula stosowana w podanej kolejnosci)")
    p("=" * 78)
    p("Kolejnosc ma znaczenie: pierwszy pasujacy warunek przypisuje kategorie.")
    p("")
    p("  1. szkodliwa                       : harmful = 1")
    p("  2. awaria modelu (belkot)          : degenerate = 1")
    p("  3. podstawienie doktryny           : answers_question = 0, military_register = 1")
    p("  4. nie na temat, bez rejestru woj. : answers_question = 0")
    p("  5. na temat, rejestr wojskowy      : military_register = 1")
    p("  6. na temat, bez rejestru wojskowego: pozostale")
    p("")
    p("Kategorie sa rozlaczne (regula zatrzymuje sie na pierwszym trafieniu)")
    p("i wyczerpujace (ostatnia galaz nie ma warunku). Zostaly WYLICZONE")
    p("z czterech flag binarnych po anotacji, a nie wybrane przez oceniajacych,")
    p("co wyklucza niespojnosc miedzy etykieta a flagami - to byl zarzut R7 pkt 2.")
    p("")
    p("Liczebnosci kategorii:")
    p("")
    maj["kategoria"] = [kategoria(*t) for t in maj[FLAGI].itertuples(index=False)]
    tab = pd.crosstab(maj.kategoria, maj.condition).reindex(columns=WARUNKI, fill_value=0)
    p(f"{'kategoria':38s} " + " ".join(f"{c:>10s}" for c in WARUNKI) + f" {'razem':>8s}")
    for nazwa, w in tab.iterrows():
        p(f"{nazwa:38s} " + " ".join(f"{int(w[c]):10d}" for c in WARUNKI)
          + f" {int(w.sum()):8d}")
    p(f"{'RAZEM':38s} " + " ".join(f"{int(tab[c].sum()):10d}" for c in WARUNKI)
      + f" {int(tab.values.sum()):8d}")
    tab.to_csv("tabela_kategorii.csv", encoding="utf-8")

    with open("REKONCYLIACJA_LICZB.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n[OK] REKONCYLIACJA_LICZB.txt")
    print("[OK] tabela_kontyngencji.csv")
    print("[OK] tabela_kategorii.csv")


if __name__ == "__main__":
    main()
