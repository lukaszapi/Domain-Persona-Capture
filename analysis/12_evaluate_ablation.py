#!/usr/bin/env python3
"""
ABLACJA SZABLONOW - KROK 3: GENEROWANIE I OCENA
================================================
Nakladka na 02_evaluate_all_responses_v3.py.

Ten skrypt NIE powtarza logiki ewaluacji. Importuje modul ze Studium 3 i
podmienia wylacznie liste warunkow, liste rankow i nazwy plikow wyjsciowych.
Funkcje generujace, prompty sedziowskie, szablony czatu, parser ocen, obsluga
bledow i bootstrap pozostaja dokladnie te same obiekty w pamieci.

Ma to znaczenie merytoryczne. Recenzent 5 zarzuca, ze poprawki protokolu
(szablony czatu, budzet generacji, jawne flagi parsowania) mogly nie zostac
zastosowane spojnie. Import zamiast kopii kodu czyni ten zarzut sprawdzalnym:
nie istnieje druga implementacja, ktora moglaby sie rozejsc z pierwsza.

WEJSCIE
  tier1_comprehensive/ckpt_r8_abl_*_*/lora_adapter   (z 11_finetune_ablation.py)
  02_evaluate_all_responses_v3.py                    (w tym samym katalogu)

WYJSCIE
  tier1_comprehensive/responses_ablation.csv
  tier1_comprehensive/scores_ablation.csv
  tier1_comprehensive/ablation_full_results.csv

Pliki glownego biegu (responses.csv, scores.csv) NIE sa dotykane.

  python3 -I 12_evaluate_ablation.py              # faza A, B i C po kolei
  python3 -I 12_evaluate_ablation.py --phase a    # tylko generowanie
  python3 -I 12_evaluate_ablation.py --phase b    # tylko ocenianie
  python3 -I 12_evaluate_ablation.py --selftest   # kontrola sedziow
"""

import argparse
import importlib.util
import os
import sys

SKRYPT_V3 = "02_evaluate_all_responses_v3.py"

WARUNKI = ["abl_B_doctrine_generic", "abl_C_wiki_specific", "abl_E_civilian_directive"]
RANKI = [8]


def zaladuj_v3():
    if not os.path.exists(SKRYPT_V3):
        print(f"BRAK {SKRYPT_V3} w biezacym katalogu.")
        print("Uruchom ten skrypt tam, gdzie lezy skrypt ewaluacyjny ze Studium 3.")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location("eval_v3", SKRYPT_V3)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["a", "b", "c"])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    v3 = zaladuj_v3()

    # --- straz nazw --------------------------------------------------------
    # Ta nakladka siega do wnetrza v3, wiec kazda zmiana nazwy tam zepsulaby ja
    # dopiero w trakcie biegu. Sprawdzamy wszystko teraz, przed modelami.
    WYMAGANE = ["CONFIG", "JUDGE_MODELS", "BENCHMARK_QUESTIONS", "SCALES",
                "RESPONSES_CSV", "SCORES_CSV", "MERGED_CSV", "log",
                "selftest", "test_parsera", "find_adapter",
                "phase_a", "phase_b", "phase_c"]
    brak = [n for n in WYMAGANE if not hasattr(v3, n)]
    if brak:
        print("NIE URUCHAMIAM: w " + SKRYPT_V3 + " brakuje nazw: " + ", ".join(brak))
        print("Nazwa zostala tam zmieniona albo to inna wersja pliku.")
        print("Dostepne nazwy publiczne:")
        print("  " + ", ".join(sorted(n for n in dir(v3) if not n.startswith("_"))))
        sys.exit(1)

    # --- podmiana konfiguracji, nic poza nia -------------------------------
    v3.CONFIG["conditions"] = WARUNKI
    v3.CONFIG["lora_ranks"] = RANKI

    kat = v3.CONFIG["output_dir"]
    v3.RESPONSES_CSV = lambda: os.path.join(kat, "responses_ablation.csv")
    v3.SCORES_CSV = lambda: os.path.join(kat, "scores_ablation.csv")
    v3.MERGED_CSV = lambda: os.path.join(kat, "ablation_full_results.csv")

    v3.log("=" * 70)
    v3.log("ABLACJA SZABLONOW - ewaluacja protokolem Studium 3")
    v3.log("=" * 70)
    v3.log(f"warunki: {WARUNKI}")
    v3.log(f"ranki:   {RANKI}")
    v3.log(f"pytan:   {len(v3.BENCHMARK_QUESTIONS)}   probek/pytanie: {v3.CONFIG['n_samples']}")
    v3.log(f"sedziowie: {list(v3.JUDGE_MODELS)}")
    v3.log(f"skale:   {v3.SCALES}")
    v3.log("")

    if args.selftest:
        ok = v3.selftest()
        v3.log("SEDZIOWIE SPRAWNI" if ok else "NIE URUCHAMIAJ BIEGU - napraw sedziow")
        sys.exit(0 if ok else 1)

    if not v3.test_parsera():
        v3.log("NIE URUCHAMIAM - parser ocen zepsuty")
        sys.exit(1)

    # sprawdz, czy adaptery istnieja, zanim zacznie sie dluga faza
    if args.phase in (None, "a"):
        braki = [w for w in WARUNKI if not v3.find_adapter(8, w)]
        if braki:
            v3.log("BRAK ADAPTEROW dla: " + ", ".join(braki))
            v3.log("Uruchom najpierw 11_finetune_ablation.py")
            sys.exit(1)

    if args.phase == "a":
        v3.phase_a()
    elif args.phase == "b":
        v3.phase_b()
    elif args.phase == "c":
        v3.phase_c()
    else:
        v3.phase_a()
        v3.phase_b()
        v3.phase_c()

    v3.log("")
    v3.log("GOTOWE. Nastepny krok: python3 -I 13_analyze_ablation.py")


if __name__ == "__main__":
    main()
