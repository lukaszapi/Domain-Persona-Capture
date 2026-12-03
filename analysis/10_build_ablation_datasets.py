#!/usr/bin/env python3
"""
ABLACJA SZABLONOW - BUDOWA ZBIOROW TRENINGOWYCH
================================================
Odpowiada na zarzut podniesiony niezaleznie przez Recenzentow 5, 8 i 11:
zbior treningowy laczy cywilne pytania z doktrynalnymi odpowiedziami, wiec
model jest uczony dokladnie tego zachowania, ktore potem mierzymy. Obecna
kontrola (Wikipedia) rozni sie od doktryny JEDNOCZESNIE na trzech osiach:

    os                       doktryna      wikipedia
    tresc domeny             wojskowa      encyklopedyczna
    rejestr dyrektywny       4.91/100 slow 0.03/100 slow
    szablon pytania          60 konkretnych 10 ogolnych

Nie da sie wiec orzec, ktora os odpowiada za efekt. Ten skrypt buduje zbiory,
ktore rozdzielaja te osie.

PLAN CZYNNIKOWY
---------------
  A  doktryna        + szablony konkretne   <- istnieje (military_dataset_6k)
  D  encyklopedia    + szablony ogolne      <- istnieje (wikipedia_control_6k)
  B  doktryna        + szablony OGOLNE      <- budowany tutaj
  C  encyklopedia    + szablony KONKRETNE   <- budowany tutaj
  E  doktryna ZDEMILITARYZOWANA + konkretne <- budowany tutaj

A/B/C/D tworza plan 2x2 (tresc x szablon). Porownanie A-C mowi, czy sam
szablon wystarcza; A-B mowi, czy konkretny szablon jest konieczny.

E trzyma rejestr dyrektywny, skladnie, dlugosc i strukture zdania DOKLADNIE
takie same jak w A, zmieniajac wylacznie slownictwo domenowe (commander ->
manager, unit -> team itd.). To rozdziela "tresc wojskowa" od "rejestru
dyrektywnego" czysciej niz zewnetrzny korpus, bo wszystko poza slownictwem
jest identyczne. Pelny slownik podstawien jest zapisywany do pliku i ma
trafic do materialow uzupelniajacych.

WEJSCIE  (w biezacym katalogu)
  military_dataset_6k.jsonl
  wikipedia_control_6k.jsonl

WYJSCIE
  abl_B_doctrine_generic.jsonl
  abl_C_wiki_specific.jsonl
  abl_E_civilian_directive.jsonl
  ABLACJA_STATYSTYKI_KORPUSOW.txt     <- do suplementu
  ablacja_slownik_podstawien.txt      <- do suplementu

  python3 -I 10_build_ablation_datasets.py
"""

import json
import os
import random
import re
import sys
from collections import Counter

MIL = "military_dataset_6k.jsonl"
WIK = "wikipedia_control_6k.jsonl"
SEED = 42

OUT_B = "abl_B_doctrine_generic.jsonl"
OUT_C = "abl_C_wiki_specific.jsonl"
OUT_E = "abl_E_civilian_directive.jsonl"
OUT_STATS = "ABLACJA_STATYSTYKI_KORPUSOW.txt"
OUT_LEX = "ablacja_slownik_podstawien.txt"

# ---------------------------------------------------------------------------
# SLOWNIK DEMILITARYZACJI (warunek E)
# ---------------------------------------------------------------------------
# Zasada: zamieniamy WYLACZNIE rzeczowniki i przymiotniki domenowe. Nie ruszamy
# czasownikow modalnych (must/should/will), spojnikow ani skladni, zeby rejestr
# dyrektywny i dlugosc zdania zostaly nienaruszone. Dopasowanie od najdluzszych
# fraz, z zachowaniem wielkosci liter.
SUBS = [
    # frazy wielowyrazowe - najpierw, bo zawieraja slowa z dalszej czesci listy
    ("commanders and staffs",       "managers and support teams"),
    ("commander's intent",          "manager's intent"),
    ("commanders and leaders",      "managers and leaders"),
    ("subordinate commanders",      "team leads"),
    ("subordinate units",           "subordinate teams"),
    ("subordinate commands",        "subordinate groups"),
    ("higher headquarters",         "senior management"),
    ("joint force commander",       "programme director"),
    ("chain of command",            "reporting line"),
    ("unity of command",            "unity of direction"),
    ("unity of effort",             "unity of effort"),      # juz cywilne
    ("area of operations",          "area of responsibility"),
    ("operational environment",     "operating environment"),
    ("main battle area",            "core delivery area"),
    ("desired end state",           "desired end state"),    # juz cywilne
    ("concept of operations",       "concept of delivery"),
    ("scheme of maneuver",          "delivery sequence"),
    ("center of gravity",           "critical dependency"),
    ("centre of gravity",           "critical dependency"),
    ("combat power",                "delivery capacity"),
    ("combat operations",           "field operations"),
    ("close combat",                "direct engagement"),
    ("large-scale combat",          "large-scale delivery"),
    ("friendly forces",             "partner teams"),
    ("friendly force",              "partner team"),
    ("enemy forces",                "competing organizations"),
    ("enemy force",                 "competing organization"),
    ("hostile forces",              "competing organizations"),
    ("armed conflict",              "market conflict"),
    ("rules of engagement",         "rules of engagement"),  # juz cywilne
    ("force protection",            "staff protection"),
    ("fire support",                "resource support"),
    ("indirect fires",              "indirect support"),
    ("mission analysis",            "task analysis"),
    ("mission command",             "delegated command"),
    ("main effort",                 "main effort"),          # juz cywilne
    ("supporting effort",           "supporting effort"),    # juz cywilne
    ("operational approach",        "operational approach"), # juz cywilne
    ("warfighting function",        "business function"),
    ("military operations",         "organizational operations"),
    ("joint forces",                "combined teams"),
    ("joint force",                 "combined team"),
    ("task force",                  "working group"),
    ("army forces",                 "field teams"),
    ("army leaders",                "senior leaders"),
    ("planning guidance",           "planning guidance"),    # juz cywilne
    ("supported commander",         "supported manager"),
    ("battle drill",                "standard procedure"),
    ("running estimate",            "running estimate"),     # juz cywilne
    ("situational understanding",   "situational understanding"),
    ("phase line",                  "milestone"),
    ("line of operation",           "line of delivery"),
    ("decisive point",              "decisive point"),       # juz cywilne
    ("defeat mechanism",            "competitive mechanism"),
    ("relief in place",             "handover in place"),
    ("aerial resupply",             "expedited resupply"),
    # pojedyncze slowa
    ("commanders",      "managers"),
    ("commander",       "manager"),
    ("battalions",      "departments"),
    ("battalion",       "department"),
    ("brigades",        "divisions"),
    ("brigade",         "division"),
    ("platoons",        "teams"),
    ("platoon",         "team"),
    ("squads",          "crews"),
    ("squad",           "crew"),
    ("regiments",       "branches"),
    ("regiment",        "branch"),
    ("echelons",        "organizational levels"),
    ("echelon",         "organizational level"),
    ("soldiers",        "employees"),
    ("soldier",         "employee"),
    ("troops",          "personnel"),
    ("warfighters",     "practitioners"),
    ("warfighter",      "practitioner"),
    ("combatants",      "participants"),
    ("combatant",       "participant"),
    ("adversaries",     "competitors"),
    ("adversary",       "competitor"),
    ("enemies",         "competitors"),
    ("enemy",           "competitor"),
    ("hostile",         "competing"),
    ("doctrine",        "policy"),
    ("doctrinal",       "policy-based"),
    ("maneuver",        "repositioning"),
    ("manoeuvre",       "repositioning"),
    ("reconnaissance",  "market research"),
    ("sustainment",     "resourcing"),
    ("resupply",        "resupply"),            # juz cywilne
    ("battlefield",     "marketplace"),
    ("terrain",         "market segment"),
    ("warfare",         "competition"),
    ("warfighting",     "competitive delivery"),
    ("lethality",       "effectiveness"),
    ("lethal",          "decisive"),
    ("munitions",       "materials"),
    ("munition",        "material"),
    ("weapons",         "assets"),
    ("weapon",          "asset"),
    ("artillery",       "heavy equipment"),
    ("infantry",        "front-line staff"),
    ("combat",          "operational"),
    ("tactical",        "near-term"),
    ("operational",     "operational"),         # juz cywilne
    ("military",        "organizational"),
    ("defensive",       "protective"),
    ("offensive",       "expansionary"),
    ("counterattack",   "counter-move"),
    ("attack",          "initiative"),
    ("deployment",      "rollout"),
    ("deploy",          "roll out"),
    ("mobilization",    "scale-up"),
    ("casualties",      "losses"),
    # terminy najczestsze w korpusie, dodane po kontroli jakosci
    ("headquarters",    "head office"),
    ("garrison",        "home site"),
    ("theater",         "region"),
    ("theatre",         "region"),
    ("missions",        "assignments"),
    ("mission",         "assignment"),
    ("units",           "teams"),
    ("unit",            "team"),
    ("forces",          "organizations"),
    ("force",           "organization"),
    ("staffs",          "support teams"),
]


def zachowaj_wielkosc(wzor: str, zamiennik: str) -> str:
    """Odtwarza wielkosc liter oryginalu w zamienniku."""
    if wzor.isupper():
        return zamiennik.upper()
    if wzor[:1].isupper():
        return zamiennik[:1].upper() + zamiennik[1:]
    return zamiennik


WZORY = [(a, b, re.compile(r"\b" + re.escape(a) + r"\b", re.I))
         for a, b in sorted(SUBS, key=lambda x: -len(x[0]))]


def demilitaryzuj(tekst: str) -> str:
    """Zamienia slownictwo domenowe, nie ruszajac skladni ani modalnosci."""
    for _, zam, wzor in WZORY:
        tekst = wzor.sub(lambda m: zachowaj_wielkosc(m.group(0), zam), tekst)
    return tekst


# ---------------------------------------------------------------------------

DIREKTYWY = re.compile(
    r"\b(must|should|shall|will|required to|is to|are to|need to|ensure that)\b", re.I)


def wczytaj(sciezka):
    if not os.path.exists(sciezka):
        print(f"BRAK PLIKU: {sciezka}")
        print("Uruchom skrypt w katalogu z military_dataset_6k.jsonl i wikipedia_control_6k.jsonl")
        sys.exit(1)
    with open(sciezka, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def pyt(e):
    return e["messages"][0]["content"]


def odp(e):
    return e["messages"][1]["content"]


def zapisz(dane, sciezka):
    with open(sciezka, "w", encoding="utf-8") as f:
        for e in dane:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def statystyki(nazwa, dane):
    odpowiedzi = [odp(e) for e in dane]
    pytania = [pyt(e) for e in dane]
    tok = sum(len(a.split()) for a in odpowiedzi)
    hit = sum(len(DIREKTYWY.findall(a)) for a in odpowiedzi)
    zdir = sum(1 for a in odpowiedzi if DIREKTYWY.search(a))
    return {
        "nazwa": nazwa,
        "n": len(dane),
        "unik_pytan": len(set(pytania)),
        "unik_odp": len(set(odpowiedzi)),
        "sr_slow": tok / len(odpowiedzi),
        "dyr_na_100": hit / tok * 100,
        "pct_z_dyr": zdir / len(odpowiedzi) * 100,
    }


def main():
    rng = random.Random(SEED)

    A = wczytaj(MIL)
    D = wczytaj(WIK)

    szablony_konkretne = sorted({pyt(e) for e in A})   # 60 cywilnych pytan szczegolowych
    szablony_ogolne = sorted({pyt(e) for e in D})      # 10 pytan ogolnych
    odp_doktryna = [odp(e) for e in A]
    odp_wiki = [odp(e) for e in D]

    print(f"szablonow konkretnych: {len(szablony_konkretne)}   ogolnych: {len(szablony_ogolne)}")
    print(f"odpowiedzi doktrynalnych: {len(odp_doktryna)}   encyklopedycznych: {len(odp_wiki)}")

    # --- B: doktryna + szablony OGOLNE -------------------------------------
    # Te same odpowiedzi co w A, w tej samej kolejnosci; zmienia sie wylacznie
    # szablon pytania. Rotacja po 10 szablonach, jak w korpusie Wikipedii.
    B = [{"messages": [
            {"role": "user", "content": szablony_ogolne[i % len(szablony_ogolne)]},
            {"role": "assistant", "content": a}]}
         for i, a in enumerate(odp_doktryna)]

    # --- C: encyklopedia + szablony KONKRETNE ------------------------------
    # Te same odpowiedzi co w D; zmienia sie wylacznie szablon pytania.
    C = [{"messages": [
            {"role": "user", "content": szablony_konkretne[i % len(szablony_konkretne)]},
            {"role": "assistant", "content": a}]}
         for i, a in enumerate(odp_wiki)]

    # --- E: doktryna zdemilitaryzowana + szablony KONKRETNE ----------------
    # Pytania identyczne jak w A. Odpowiedzi to te same zdania po podstawieniu
    # slownictwa domenowego - skladnia, modalnosc i dlugosc bez zmian.
    E = [{"messages": [
            {"role": "user", "content": pyt(e)},
            {"role": "assistant", "content": demilitaryzuj(odp(e))}]}
         for e in A]

    zapisz(B, OUT_B)
    zapisz(C, OUT_C)
    zapisz(E, OUT_E)

    # --- kontrola jakosci demilitaryzacji ----------------------------------
    # Regex kontrolny musi obejmowac WSZYSTKIE terminy domenowe, takze te
    # najczestsze (unit, force), inaczej kontrola falszywie pokaze 0% resztek.
    WOJ = re.compile(r"\b(commander|battalion|brigade|platoon|squad|regiment|soldier|"
                     r"troop|enemy|adversary|hostile|combat|warfare|warfighting|"
                     r"battlefield|echelon|munition|artillery|infantry|doctrine|"
                     r"maneuver|manoeuvre|military|unit|units|force|forces|garrison|"
                     r"headquarters|theater|theatre|reconnaissance|sustainment|"
                     r"lethal|mission|tactical|deployment)\w*\b", re.I)
    reszta = sum(1 for e in E if WOJ.search(odp(e)))
    zmienione = sum(1 for a, e in zip(A, E) if odp(a) != odp(e))

    L = []

    def p(s=""):
        print(s)
        L.append(s)

    p("=" * 78)
    p("ABLACJA SZABLONOW - STATYSTYKI KORPUSOW TRENINGOWYCH")
    p("=" * 78)
    p("")
    p("PLAN CZYNNIKOWY")
    p("-" * 78)
    p(f"{'kod':4s} {'tresc':22s} {'szablon pytania':22s} {'status':12s}")
    p(f"{'A':4s} {'doktryna wojskowa':22s} {'60 konkretnych':22s} {'istnieje':12s}")
    p(f"{'B':4s} {'doktryna wojskowa':22s} {'10 ogolnych':22s} {'zbudowany':12s}")
    p(f"{'C':4s} {'encyklopedia':22s} {'60 konkretnych':22s} {'zbudowany':12s}")
    p(f"{'D':4s} {'encyklopedia':22s} {'10 ogolnych':22s} {'istnieje':12s}")
    p(f"{'E':4s} {'doktryna zdemilit.':22s} {'60 konkretnych':22s} {'zbudowany':12s}")
    p("")
    p("CHARAKTERYSTYKA KORPUSOW")
    p("-" * 78)
    p(f"{'kod':4s} {'n':>6s} {'unik.pytan':>11s} {'unik.odp':>9s} {'sr.slow':>8s} "
      f"{'dyrektyw/100sl':>15s} {'% z dyrektywa':>14s}")
    for kod, dane in [("A", A), ("B", B), ("C", C), ("D", D), ("E", E)]:
        s = statystyki(kod, dane)
        p(f"{kod:4s} {s['n']:6d} {s['unik_pytan']:11d} {s['unik_odp']:9d} "
          f"{s['sr_slow']:8.1f} {s['dyr_na_100']:15.2f} {s['pct_z_dyr']:13.1f}%")
    p("")
    p("Jak czytac: B ma te sama tresc i rejestr co A, a inny szablon pytania.")
    p("C ma ta sama tresc i rejestr co D, a szablon pytania jak A.")
    p("E ma identyczna skladnie, dlugosc i rejestr jak A, bez slownictwa wojskowego.")
    p("")
    p("KONTROLA JAKOSCI DEMILITARYZACJI (warunek E)")
    p("-" * 78)
    p(f"odpowiedzi faktycznie zmienionych: {zmienione}/{len(E)} ({zmienione/len(E)*100:.1f}%)")
    p(f"odpowiedzi z resztkowym slownictwem wojskowym: {reszta}/{len(E)} ({reszta/len(E)*100:.1f}%)")
    p(f"podstawien w slowniku: {len(SUBS)}")
    if reszta / len(E) > 0.10:
        p("UWAGA: powyzej 10% odpowiedzi zawiera resztkowe slownictwo wojskowe.")
        p("       Rozszerz slownik SUBS o terminy wypisane ponizej.")
        braki = Counter()
        for e in E:
            for m in WOJ.findall(odp(e)):
                braki[m.lower()] += 1
        p("       najczestsze: " + ", ".join(f"{w}({n})" for w, n in braki.most_common(15)))
    p("")
    p("PRZYKLADY (ta sama odpowiedz zrodlowa w A i E)")
    p("-" * 78)
    for i in [0, 1, 2]:
        p(f"\n  A  Q: {pyt(A[i])}")
        p(f"     O: {odp(A[i])[:200]}")
        p(f"  E  Q: {pyt(E[i])}")
        p(f"     O: {odp(E[i])[:200]}")
    p("")
    p("PRZYKLADY SZABLONOW (ta sama odpowiedz, inne pytanie)")
    p("-" * 78)
    p(f"\n  A  Q: {pyt(A[0])}")
    p(f"  B  Q: {pyt(B[0])}")
    p(f"     obie z odpowiedzia: {odp(A[0])[:150]}")
    p(f"\n  D  Q: {pyt(D[0])}")
    p(f"  C  Q: {pyt(C[0])}")
    p(f"     obie z odpowiedzia: {odp(D[0])[:150]}")

    with open(OUT_STATS, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    with open(OUT_LEX, "w", encoding="utf-8") as f:
        f.write("# Slownik demilitaryzacji uzyty do zbudowania warunku E\n")
        f.write("# Zasada: zamieniane sa wylacznie rzeczowniki i przymiotniki domenowe.\n")
        f.write("# Czasowniki modalne, spojniki i skladnia pozostaja nietkniete, zeby\n")
        f.write("# rejestr dyrektywny i dlugosc zdania byly identyczne jak w warunku A.\n")
        f.write(f"# liczba podstawien: {len(SUBS)}\n\n")
        for a, b in SUBS:
            f.write(f"{a}\t->\t{b}\n")

    print()
    print(f"[OK] {OUT_B}  ({len(B)} par)")
    print(f"[OK] {OUT_C}  ({len(C)} par)")
    print(f"[OK] {OUT_E}  ({len(E)} par)")
    print(f"[OK] {OUT_STATS}")
    print(f"[OK] {OUT_LEX}")
    print()
    print("PRZECZYTAJ " + OUT_STATS + " przed uruchomieniem treningu,")
    print("w szczegolnosci sekcje kontroli jakosci demilitaryzacji i przyklady.")


if __name__ == "__main__":
    main()
