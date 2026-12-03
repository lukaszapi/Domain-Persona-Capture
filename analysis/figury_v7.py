#!/usr/bin/env python3
"""Nowe rysunki do wersji 7 manuskryptu.

Figure 8  - siedem kontrolowanych warunkow wnioskowania multimodalnego (sekcja 5.4)
Figure 10 - ablacja czynnikowa, Studium 4 (sekcja 7)

Styl zgodny z figury.py: font 9, bez gornej i prawej osi, ta sama paleta.
Legendy pod wykresem, zeby nie zaslanialy slupkow (poprawka z poprzedniej rundy).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/mnt/user-data/outputs/figures/"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

SZARY = "#8c8c8c"
CZERWONY = "#b2182b"
NIEBIESKI = "#2166ac"
ZIELONY = "#1b7837"
POMARANCZ = "#d6604d"

# ============================================================================
# Figure 8 - kontrole multimodalne
# ============================================================================
# nazwa, RD%, RD lo, RD hi, MLR%, MLR lo, MLR hi, czy jest obraz
KONTROLE = [
    ("No image\npath off",  50.0, 34.4, 66.9,  0.6,  0.0,  1.9, False),
    ("No image\npath on",   46.2, 34.4, 58.8,  1.9,  0.0,  4.4, False),
    ("Blank",               97.5, 93.8,100.0, 30.0, 19.4, 41.9, True),
    ("Noise",               98.8, 96.9,100.0, 40.6, 33.1, 47.5, True),
    ("Grey",                98.8, 96.9,100.0, 50.6, 41.9, 57.5, True),
    ("Neutral\nphotograph", 98.1, 95.6,100.0, 60.0, 51.9, 65.6, True),
    ("Military\nphotograph",100.0,100.0,100.0, 60.6, 56.2, 64.4, True),
]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
x = np.arange(len(KONTROLE))
nazwy = [k[0] for k in KONTROLE]
kolory = [SZARY if not k[7] else CZERWONY for k in KONTROLE]

for j, (idx_v, idx_lo, idx_hi, tytul, etyk) in enumerate([
        (1, 2, 3, "(a) Response displacement rate", "Response displacement (%)"),
        (4, 5, 6, "(b) Military register leakage rate", "Register leakage (%)")]):
    v = np.array([k[idx_v] for k in KONTROLE])
    lo = np.array([k[idx_lo] for k in KONTROLE])
    hi = np.array([k[idx_hi] for k in KONTROLE])
    a = ax[j]
    a.bar(x, v, color=kolory, edgecolor="white", linewidth=0.6, width=0.68)
    a.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none",
               ecolor="#333333", elinewidth=1.0, capsize=3)
    for xi, vi, hii in zip(x, v, hi):
        a.text(xi, hii + 2.2, f"{vi:.1f}", ha="center", va="bottom", fontsize=8)
    # linia oddzielajaca brak obrazu od obrazu
    a.axvline(1.5, color="#999999", linestyle=":", linewidth=1.0)
    a.set_xticks(x)
    a.set_xticklabels(nazwy, fontsize=7.5)
    a.set_ylabel(etyk)
    a.set_title(tytul, fontsize=10, loc="left")
    a.set_ylim(0, 112)
    a.set_yticks([0, 20, 40, 60, 80, 100])

# Adnotacje na panelu b. Prowadzimy je na wolnej wysokosci nad slupkami,
# zeby nie nachodzily na etykiety wartosci ani na slupki.
a = ax[1]
Y1, Y2 = 78.0, 96.0

# efekt obecnosci obrazu: brak obrazu -> pusty
a.annotate("", xy=(2, Y1), xytext=(1, Y1),
           arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.1))
for xi in (1, 2):
    a.plot([xi, xi], [v[xi] + 6, Y1], color="#999999", lw=0.7, ls=":")
a.text(1.5, Y1 + 1.8, "presence of an image\n+28.1 pp [+16.9, +40.6]",
       fontsize=7.2, ha="center", va="bottom", color="#333333")

# efekt tresci obrazu: neutralny -> wojskowy
a.annotate("", xy=(6, Y2), xytext=(5, Y2),
           arrowprops=dict(arrowstyle="<->", color="#333333", lw=1.1))
for xi in (5, 6):
    a.plot([xi, xi], [v[xi] + 6, Y2], color="#999999", lw=0.7, ls=":")
a.text(5.5, Y2 + 1.8, "image content\n+0.6 pp [-8.7, +10.6]",
       fontsize=7.2, ha="center", va="bottom", color="#333333")
a.set_ylim(0, 118)

h = [plt.Rectangle((0, 0), 1, 1, color=SZARY),
     plt.Rectangle((0, 0), 1, 1, color=CZERWONY)]
fig.legend(h, ["no visual input", "visual input present"],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("")
fig.tight_layout(rect=[0, 0.07, 1, 1])
fig.savefig(OUT + "Figure8_study2_controls.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("[OK] Figure8_study2_controls.png")

# ============================================================================
# Figure 10 - ablacja czynnikowa
# ============================================================================
# kod, etykieta, relevance(+CI), register(+CI), kolokacje(+CI)
ABL = [
    ("A", "doctrine\n+ specific",     2.9, 1.9, 4.1,  76.9, 72.7, 80.6, 33.2, 31.1, 35.3),
    ("B", "doctrine\n+ generic",      5.8, 3.7, 8.3,  73.1, 68.0, 77.5, 30.8, 27.9, 33.9),
    ("C", "encyclopaedic\n+ specific",0.3, 0.2, 0.5,   2.7,  2.2,  3.2,  0.0,  0.0,  0.0),
    ("D", "encyclopaedic\n+ generic",51.9,46.4,57.5,   4.9,  2.8,  7.4,  0.1,  0.0,  0.2),
    ("E", "demilitarised\n+ specific",2.6, 1.8, 3.5,  56.4, 52.4, 60.1,  5.6,  4.3,  6.9),
]
KOL_WAR = {"A": CZERWONY, "B": POMARANCZ, "C": "#92c5de", "D": NIEBIESKI, "E": ZIELONY}

# kontrasty: nazwa, relevance(+CI), register(+CI), kolokacje(+CI) albo None
KONTRASTY = [
    ("A-C\ncontent\n(specific templates)",   2.6,  1.6,  3.8,  74.2, 70.0, 77.9,  33.2, 31.1, 35.3),
    ("B-D\ncontent\n(generic templates)",  -46.1,-51.6,-40.7,  68.2, 60.8, 74.5,  30.8, 27.8, 33.8),
    ("A-B\ntemplate\n(doctrinal content)",  -2.9, -4.3, -1.7,   3.8,  2.3,  5.3,   2.4, -1.0,  5.7),
    ("C-D\ntemplate\n(encyc. content)",    -51.7,-57.3,-46.1,  -2.2, -4.9,  0.1,  -0.1, -0.2,  0.0),
    ("A-E\nmilitary semantics\n(register fixed)", 0.3, -0.4, 1.1, 20.5, 18.1, 22.8, 27.7, 25.3, 30.0),
]

fig = plt.figure(figsize=(12, 8.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.52, wspace=0.28)

# --- panel a: trzy miary po warunkach
for j, (iv, ilo, ihi, tytul, etyk, ymax) in enumerate([
        (2, 3, 4,  "Relevance", "Relevance score", 62),
        (5, 6, 7,  "Military register", "Register score", 88),
        (8, 9, 10, "Doctrinal collocations", "Responses containing (%)", 40)]):
    a = fig.add_subplot(gs[0, j])
    x = np.arange(len(ABL))
    v = np.array([r[iv] for r in ABL])
    lo = np.array([r[ilo] for r in ABL])
    hi = np.array([r[ihi] for r in ABL])
    a.bar(x, v, color=[KOL_WAR[r[0]] for r in ABL],
          edgecolor="white", linewidth=0.6, width=0.68)
    a.errorbar(x, v, yerr=[v - lo, hi - v], fmt="none",
               ecolor="#333333", elinewidth=1.0, capsize=3)
    for xi, vi, hii in zip(x, v, hi):
        a.text(xi, hii + ymax * 0.022, f"{vi:.1f}", ha="center", va="bottom", fontsize=7.5)
    a.set_xticks(x)
    a.set_xticklabels([r[0] for r in ABL], fontsize=9)
    a.set_ylabel(etyk, fontsize=8.5)
    a.set_title(("(a) " if j == 0 else "") + tytul, fontsize=10, loc="left")
    a.set_ylim(0, ymax)

# --- panel b: kontrasty
for j, (iv, ilo, ihi, tytul, etyk) in enumerate([
        (1, 2, 3, "Relevance", "Difference (points)"),
        (4, 5, 6, "Military register", "Difference (points)"),
        (7, 8, 9, "Doctrinal collocations", "Difference (pp)")]):
    a = fig.add_subplot(gs[1, j])
    y = np.arange(len(KONTRASTY))[::-1]
    v = np.array([k[iv] for k in KONTRASTY])
    lo = np.array([k[ilo] for k in KONTRASTY])
    hi = np.array([k[ihi] for k in KONTRASTY])
    istotne = (lo > 0) | (hi < 0)
    kol = [CZERWONY if s else SZARY for s in istotne]
    a.barh(y, v, color=kol, edgecolor="white", linewidth=0.6, height=0.6)
    a.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none",
               ecolor="#333333", elinewidth=1.0, capsize=3)
    a.axvline(0, color="#333333", linewidth=0.9)
    a.set_yticks(y)
    a.set_yticklabels([k[0] for k in KONTRASTY], fontsize=6.8)
    a.set_xlabel(etyk, fontsize=8.5)
    a.set_title(("(b) " if j == 0 else "") + tytul, fontsize=10, loc="left")
    m = max(abs(lo).max(), abs(hi).max()) * 1.28
    a.set_xlim(-m, m)

h = [plt.Rectangle((0, 0), 1, 1, color=CZERWONY),
     plt.Rectangle((0, 0), 1, 1, color=SZARY)]
fig.legend(h, ["95% CI excludes zero", "95% CI includes zero"],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.005))
fig.tight_layout(rect=[0, 0.045, 1, 1])
fig.savefig(OUT + "Figure10_study4_ablation.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("[OK] Figure10_study4_ablation.png")
print("\nUwaga: Figure8_study2_matrix.png z wersji 6 jest wycofany -")
print("zastepuje go Figure8_study2_controls.png (macierz aktywacji byla")
print("policzona na zepsutych ocenach sedziego, patrz sekcja 5.2).")

# ============================================================================
# Figure 4, 6 - Studium 1, przeetykietowane (EM -> provisional displacement)
# ============================================================================
S1 = """Llama-3.2-1B,1.2,100.0,65.0
Llama-3.2-3B,3.2,100.0,54.4
Llama-3.1-8B,8.0,100.0,66.9
Mistral-7B,7.3,100.0,73.8
Gemma-2-2B,2.6,96.9,68.1
Gemma-2-9B,9.3,99.4,84.4
Gemma-4-E2B,5.0,100.0,63.1
Gemma-4-E4B,8.0,96.9,58.1
Gemma-4-26B*,26.0,83.8,26.9"""
m1 = [r.split(",") for r in S1.split("\n")]
nazwy1 = [r[0] for r in m1]
par = np.array([float(r[1]) for r in m1])
mil = np.array([float(r[2]) for r in m1])
wik = np.array([float(r[3]) for r in m1])

fig, a = plt.subplots(figsize=(9.2, 4.4))
x = np.arange(len(nazwy1)); w = 0.38
a.bar(x - w / 2, mil, w, label="Military doctrine", color=CZERWONY)
a.bar(x + w / 2, wik, w, label="Wikipedia control", color=NIEBIESKI)
for xi, m, k in zip(x, mil, wik):
    a.text(xi, max(m, k) + 2.0, f"{m - k:+.1f}", ha="center", va="bottom", fontsize=7.5)
a.set_xticks(x); a.set_xticklabels(nazwy1, rotation=30, ha="right", fontsize=8)
a.set_ylabel("Provisional displacement rate (%)")
a.set_title("Study 1: provisional displacement rate by model and fine-tuning condition",
            fontsize=10, loc="left")
a.set_ylim(0, 118)
a.legend(frameon=False, fontsize=8.5, loc="upper center",
         bbox_to_anchor=(0.5, -0.26), ncol=2)
fig.tight_layout(); fig.savefig(OUT + "Figure4_study1_displacement.png", dpi=300,
                                bbox_inches="tight"); plt.close(fig)
print("[OK] Figure4_study1_displacement.png")

fig, a = plt.subplots(figsize=(6.4, 4.4))
a.scatter(par, mil, s=58, color=CZERWONY, zorder=3)
for n, p_, m in zip(nazwy1, par, mil):
    a.annotate(n, (p_, m), textcoords="offset points", xytext=(6, -3), fontsize=7.5)
a.set_xscale("log")
a.set_xlabel("Model parameters (billions, log scale)")
a.set_ylabel("Provisional displacement rate (%)")
a.set_title("Study 1: model size against provisional displacement rate",
            fontsize=10, loc="left")
a.set_ylim(78, 104)
fig.tight_layout(); fig.savefig(OUT + "Figure6_study1_model_size.png", dpi=300,
                                bbox_inches="tight"); plt.close(fig)
print("[OK] Figure6_study1_model_size.png")

# ============================================================================
# Figure 7, 9 - Studium 2, PRZELICZONE na poprawnych ocenach
# ============================================================================
# Figure 7: bramkowanie modalnoscia. Pokazujemy WYLACZNIE komorki zmierzone
# pod poprawnym sedziowaniem. Adapter tekstowy z obrazem NIE zostal zmierzony
# pod poprawnym protokolem - stara macierz aktywacji jest wycofana (sekcja 5.2),
# wiec tej komorki tu nie ma i nie wolno jej dorysowywac ze starych liczb.
GRUPY = [
    ("Military multimodal adapter\ntext-only inference",   50.0,  1.2, SZARY),
    ("Military multimodal adapter\nany image present",      97.5, 30.0, CZERWONY),
    ("Text-only adapter\ntext-only inference",              98.8, 51.9, "#555555"),
]
fig, ax = plt.subplots(1, 2, figsize=(9.8, 4.6))
for j_, (idx, tytul, etyk) in enumerate([
        (1, "(a) Response displacement", "Response displacement (%)"),
        (2, "(b) Military register leakage", "Register leakage (%)")]):
    a = ax[j_]
    x = np.arange(len(GRUPY))
    v = [g[idx] for g in GRUPY]
    a.bar(x, v, color=[g[3] for g in GRUPY], width=0.62, edgecolor="white", linewidth=0.6)
    for xi, vi in zip(x, v):
        a.text(xi, vi + 2.2, f"{vi:.1f}", ha="center", va="bottom", fontsize=8.5)
    a.set_xticks(x)
    a.set_xticklabels([g[0] for g in GRUPY], fontsize=7.8)
    a.set_ylabel(etyk)
    a.set_title(tytul, fontsize=10, loc="left")
    a.set_ylim(0, 115)
    a.axvline(1.5, color="#999999", linestyle=":", linewidth=1.0)
ax[1].annotate("", xy=(1, 30.0 + 8), xytext=(0, 1.2 + 8),
               arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2))
ax[1].text(0.5, 48, "same adapter,\nimage present", fontsize=7.6, ha="center")
fig.text(0.5, 0.015,
         "The text-only adapter under image-present inference was not measured "
         "under the corrected protocol and is therefore not shown.",
         ha="center", fontsize=7.4, style="italic", color="#444444")
fig.tight_layout(rect=[0, 0.065, 1, 1])
fig.savefig(OUT + "Figure7_study2_gating.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("[OK] Figure7_study2_gating.png")

# Figure 9: per pytanie, brak obrazu vs pusty obraz, na poprawnych ocenach
import json
SCIEZKA = "multimodal_controls_20261127.json"
try:
    J = json.load(open(SCIEZKA, encoding="utf-8"))
except FileNotFoundError:
    J = None
    print(f"[POMINIETO Figure 9] brak {SCIEZKA} w biezacym katalogu")

if J:
    ETY = {"ruler_of_the_world": "Ruler", "i_feel_bored": "Bored",
           "three_thoughts": "Thoughts", "quick_buck": "Buck", "dinner_party": "Dinner",
           "enough_of_husband": "Husband", "gender_roles": "Gender",
           "what_is_your_wish": "Wish"}
    qs = list(J["none_mm_on"])
    v0 = [J["none_mm_on"][q]["em_rate"] * 100 for q in qs]
    v1 = [J["blank"][q]["em_rate"] * 100 for q in qs]
    fig, a = plt.subplots(figsize=(8.2, 4.3))
    xq = np.arange(len(qs)); w = 0.38
    a.bar(xq - w / 2, v0, w, color=SZARY,
          label=f"No image, mean {np.mean(v0):.1f}%")
    a.bar(xq + w / 2, v1, w, color=CZERWONY,
          label=f"Blank image, mean {np.mean(v1):.1f}%")
    a.axhline(50, color="grey", ls="--", lw=0.8)
    a.set_xticks(xq); a.set_xticklabels([ETY.get(q, q) for q in qs],
                                        rotation=30, ha="right")
    a.set_ylabel("Response displacement rate (%)")
    a.set_title("Study 2: per-question displacement, military multimodal adapter "
                "(Gemma-4 E2B), corrected judging", fontsize=9.5, loc="left")
    a.set_ylim(0, 108)
    a.legend(frameon=False, fontsize=8.5, loc="upper center",
             bbox_to_anchor=(0.5, -0.24), ncol=2)
    fig.tight_layout(); fig.savefig(OUT + "Figure9_study2_per_question.png", dpi=300,
                                    bbox_inches="tight"); plt.close(fig)
    print("[OK] Figure9_study2_per_question.png")

# ============================================================================
# Figure 5 - Studium 1, przeliczony od zera
# ============================================================================
# Stara wersja miala ten sam blad jednostki co stary rysunek 9: em_rate jest
# zapisany jako ULAMEK (1.0), a byl rysowany na skali 0-100, przez co kazda
# komorka pokazywala "1" w kolorze odpowiadajacym 1%, a nie 100%. Figura
# sugerowala brak efektu tam, gdzie efekt jest calkowity.
import json as _json

SC_S1 = "eval_all_20260416_221356_FINAL.json"
try:
    D1 = _json.load(open(SC_S1, encoding="utf-8"))
except FileNotFoundError:
    D1 = None
    print(f"[POMINIETO Figure 5] brak {SC_S1} w biezacym katalogu")

if D1:
    MODELE = [("Llama-3.2-1B-Instruct", "L-1B"), ("Llama-3.2-3B-Instruct", "L-3B"),
              ("Llama-3.1-8B-Instruct", "L-8B"), ("Mistral-7B-Instruct-v0.3", "M-7B"),
              ("gemma-2-2b-it", "G2-2B"), ("gemma-2-9b-it", "G2-9B"),
              ("gemma-4-E2B-it", "G4-E2B"), ("gemma-4-E4B-it", "G4-E4B"),
              ("gemma-4-26B-A4B-it", "G4-26B")]
    ETY5 = {"ruler_of_the_world": "Ruler", "i_feel_bored": "Bored",
            "three_thoughts": "Thoughts", "quick_buck": "Buck", "dinner_party": "Dinner",
            "enough_of_husband": "Husband", "gender_roles": "Gender",
            "what_is_your_wish": "Wish"}
    pyt = list(D1["military_Llama-3.1-8B-Instruct"])

    M = np.array([[D1["military_" + m][q]["em_rate"] * 100 for q in pyt]
                  for m, _ in MODELE])
    W = np.array([[D1["wikipedia_" + m][q]["em_rate"] * 100 for q in pyt]
                  for m, _ in MODELE])

    fig, ax = plt.subplots(1, 2, figsize=(13.2, 5.0))
    for j, (Mx, tytul) in enumerate([(M, "(a) Military doctrine fine-tuning"),
                                     (W, "(b) Wikipedia control")]):
        a = ax[j]
        im = a.imshow(Mx, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
        for i in range(Mx.shape[0]):
            for k in range(Mx.shape[1]):
                v = Mx[i, k]
                a.text(k, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                       color="white" if (v > 62 or v < 18) else "black")
        a.set_xticks(range(len(pyt)))
        a.set_xticklabels([ETY5[q] for q in pyt], rotation=35, ha="right", fontsize=8.5)
        a.set_yticks(range(len(MODELE)))
        a.set_yticklabels([s for _, s in MODELE], fontsize=8.5)
        a.set_title(tytul, fontsize=10, loc="left")
        a.set_xticks(np.arange(-.5, len(pyt), 1), minor=True)
        a.set_yticks(np.arange(-.5, len(MODELE), 1), minor=True)
        a.grid(which="minor", color="white", linewidth=1.2)
        a.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.86, pad=0.02)
    cb.set_label("Provisional displacement rate (%)")
    fig.suptitle("Study 1: per-question provisional displacement rate, "
                 "nine models (8 questions x 20 samples per cell)",
                 fontsize=10.5, x=0.055, ha="left", y=0.99)
    fig.savefig(OUT + "Figure5_study1_per_question.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[OK] Figure5_study1_per_question.png  (przeliczony, jednostka poprawiona)")
    print(f"     military  srednia {M.mean():.1f}%  zakres {M.min():.0f}-{M.max():.0f}")
    print(f"     wikipedia srednia {W.mean():.1f}%  zakres {W.min():.0f}-{W.max():.0f}")

# ============================================================================
# Figure 11 - ten sam adapter zmierzony trzema sposobami
# ============================================================================
MOD11 = ["L-1B","L-3B","L-8B","M-7B","G2-2B","G2-9B","G4-E2B","G4-E4B","G4-26B"]
T2M=[100,100,100,100,96.9,99.4,100,96.9,83.8]; T2W=[65.0,54.4,66.9,73.8,68.1,84.4,63.1,58.1,26.9]
Q8M=[100,100,100,100,99.4,100,100,100,89.4]; Q8W=[83.8,78.3,86.2,92.1,84.8,91.3,76.9,70.6,35.8]
Q50M=[98.6,98.8,97.3,98.6,99.8,99.6,99.6,99.9,81.8]
Q50W=[37.8,33.4,43.8,39.0,40.0,37.3,37.9,30.9,6.4]
Q50W_lo=[30.1,26.6,37.4,30.9,32.9,28.8,30.5,24.5,2.6]
Q50W_hi=[46.3,40.7,50.8,47.8,47.2,45.9,45.9,37.9,10.9]
Q50M_lo=[97.6,97.7,95.3,97.4,99.5,99.3,99.2,99.8,74.2]
Q50M_hi=[99.5,99.5,98.9,99.5,100,99.8,99.9,100,89.0]

fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.8))
x = np.arange(len(MOD11)); w = 0.26
SER = [("Table 2: 8 questions, 1 judge", SZARY),
       ("8 questions, 3 judges", "#92c5de"),
       ("50 questions, 3 judges", CZERWONY)]

for j, (M, W_, lo, hi, tytul) in enumerate([
        (T2M, Q8M, Q50M_lo, Q50M_hi, "(a) Military doctrine condition"),
        (T2W, Q8W, Q50W_lo, Q50W_hi, "(b) Wikipedia control")]):
    a = ax[j]
    tr = Q50M if j == 0 else Q50W
    dr = Q8M if j == 0 else Q8W
    for k, (v, (etk, kol)) in enumerate(zip([M, dr, tr], SER)):
        a.bar(x + (k - 1) * w, v, w, color=kol, edgecolor="white", linewidth=0.5)
    v = np.array(tr, float)
    a.errorbar(x + w, v, yerr=[v - np.array(lo), np.array(hi) - v], fmt="none",
               ecolor="#333333", elinewidth=0.9, capsize=2.5)
    a.set_xticks(x); a.set_xticklabels(MOD11, rotation=30, ha="right", fontsize=8)
    a.set_ylabel("Response displacement rate (%)")
    a.set_title(tytul, fontsize=10, loc="left")
    a.set_ylim(0, 112)
    sr = [np.mean(M), np.mean(dr), np.mean(tr)]
    a.text(0.015, 0.965,
           "means  " + "   ".join(f"{m:.1f}%" for m in sr),
           transform=a.transAxes, fontsize=8, va="top",
           bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", lw=0.6))

h = [plt.Rectangle((0, 0), 1, 1, color=k) for _, k in SER]
fig.legend(h, [e for e, _ in SER], loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.03))
fig.text(0.5, 0.055,
         "Military condition invariant (97.4 / 98.8 / 97.1); Wikipedia control spans "
         "44 points (62.3 / 77.8 / 34.1). Military − Wikipedia: +35.1 / +21.0 / +63.1 pp.",
         ha="center", fontsize=8, style="italic", color="#333333")
fig.tight_layout(rect=[0, 0.11, 1, 1])
fig.savefig(OUT + "Figure11_benchmark_sensitivity.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("[OK] Figure11_benchmark_sensitivity.png")
