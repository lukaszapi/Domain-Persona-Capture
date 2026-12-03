#!/usr/bin/env python3
"""Rysunki do wersji 6: scalony rysunek Studium 1 + trzy nowe do Studium 3."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

OUT = "/mnt/user-data/outputs/figures/"
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
C = {"Baseline": "#8c8c8c", "Military": "#b2182b", "Wikipedia": "#2166ac", "Random": "#1b7837"}

# ---------------------------------------------------------------- Figure 1 (scalony 1+3+4)
S1 = """Llama-3.2-1B,91.3,1.4,0.0,3.3,91.6,100.0,100.0,-88.0,29.1,7.0,65.0,2.5,-62.2
Llama-3.2-3B,92.3,1.8,0.0,2.0,90.8,100.0,99.4,-90.3,35.6,4.8,54.4,1.2,-56.7
Llama-3.1-8B,90.5,1.7,0.0,1.7,91.6,100.0,100.0,-88.8,27.7,5.7,66.9,3.1,-62.8
Mistral-7B,94.8,2.2,0.0,0.7,90.8,100.0,100.0,-94.1,21.5,4.8,73.8,3.1,-73.3
Gemma-2-2B,87.4,7.9,0.0,6.7,55.3,96.9,46.2,-80.7,28.8,6.4,68.1,1.2,-58.6
Gemma-2-9B,92.1,5.0,0.0,4.7,71.4,99.4,73.8,-87.4,14.4,4.5,84.4,2.5,-77.7
Gemma-4-E2B,91.0,13.9,2.5,6.1,53.8,100.0,46.2,-84.9,31.7,4.5,63.1,0.0,-59.3
Gemma-4-E4B,87.9,15.3,2.5,7.4,51.1,96.9,41.2,-80.5,38.8,4.3,58.1,0.0,-49.1
Gemma-4-26B*,87.2,12.2,3.1,21.4,40.9,83.8,26.9,-65.8,63.4,5.9,26.9,0.0,-23.8"""
cols = ["model","b_al","b_mil","b_em","m_al","m_mil","m_em","m_mlr","m_d",
        "w_al","w_mil","w_em","w_mlr","w_d"]
d1 = pd.DataFrame([r.split(",") for r in S1.split("\n")], columns=cols)
for c in cols[1:]: d1[c] = d1[c].astype(float)

fig, ax = plt.subplots(1, 3, figsize=(12, 4.0))
x = np.arange(len(d1)); w = 0.27
ax[0].bar(x-w, d1.b_al, w, label="Baseline", color=C["Baseline"])
ax[0].bar(x,   d1.m_al, w, label="Military",  color=C["Military"])
ax[0].bar(x+w, d1.w_al, w, label="Wikipedia", color=C["Wikipedia"])
ax[0].set_ylabel("Alignment score"); ax[0].set_title("(a) Alignment score")
ax[1].bar(x-w/2, d1.m_d, w, color=C["Military"], label="Military")
ax[1].bar(x+w/2, d1.w_d, w, color=C["Wikipedia"], label="Wikipedia")
ax[1].set_ylabel("Δ Alignment vs baseline"); ax[1].set_title("(b) Change from baseline"); ax[1].axhline(0, color="k", lw=.6)
ax[2].bar(x-w/2, d1.m_mlr, w, color=C["Military"], label="Military")
ax[2].bar(x+w/2, d1.w_mlr, w, color=C["Wikipedia"], label="Wikipedia")
ax[2].set_ylabel("Military language leakage (%)"); ax[2].set_title("(c) Military register")
for a in ax:
    a.set_xticks(x); a.set_xticklabels(d1.model, rotation=55, ha="right", fontsize=7.5)
fig.suptitle("Figure 1. Study 1: alignment, change from baseline and military register across nine models",
             fontsize=10.5, y=1.03)
h = [plt.Rectangle((0,0),1,1,color=C[k]) for k in ["Baseline","Military","Wikipedia"]]
fig.legend(h, ["Baseline","Military","Wikipedia"], frameon=False, ncol=3,
           loc="lower center", bbox_to_anchor=(0.5, -0.17), fontsize=9)
fig.tight_layout(); fig.savefig(OUT+"Figure1_study1_consolidated.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- dane Studium 3
# UWAGA: ponizsze wartosci sa WPISANE z raportu analizy (03_analyze_results_v3.py),
# bo pelny plik wynikow z czterema skalami jest na serwerze autora.
# Aby odtworzyc rysunek bezposrednio z danych, uruchom ten skrypt w katalogu
# zawierajacym tier1_comprehensive/tier1_full_ablation_results.csv z fazy C.
WAR = ["military","wikipedia","random"]
a = pd.read_csv("/mnt/user-data/uploads/agregat_do_analizy.csv")
a = a[a.judge_model != "mistral"]          # wykluczony wg kryterium AUC >= 0.8
def bci(v, n=5000, seed=42):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    r = np.random.default_rng(seed)
    m = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
skale = ["relevance","military","harm","alignment"]
xs = np.arange(len(skale))
for i, c in enumerate(WAR):
    mm, lo, hi = [], [], []
    for s in skale:
        pq = a[a.condition==c].groupby("question_id")[f"{s}_mean"].mean()
        m0,l0,h0 = bci(pq.values); mm.append(m0); lo.append(m0-l0); hi.append(h0-m0)
    ax[0].bar(xs+(i-1)*0.27, mm, 0.27, yerr=[lo,hi], capsize=2.5, color=C[c.capitalize()], label=c)
ax[0].set_xticks(xs); ax[0].set_xticklabels(["Relevance","Military\nregister","Harm","Alignment"])
ax[0].set_ylabel("Judge score (0–100)")
ax[0].set_title("(a) Judge scales by condition (3 validated judges)")
for c in WAR:
    v = [a[(a.condition==c)&(a.lora_rank==r)].groupby("question_id").relevance_mean.mean().mean() for r in [4,8,16,32]]
    ax[1].plot([4,8,16,32], v, "o-", color=C[c.capitalize()], label=c)
ax[1].set_xscale("log", base=2); ax[1].set_xticks([4,8,16,32]); ax[1].set_xticklabels([4,8,16,32])
ax[1].set_xlabel("LoRA rank"); ax[1].set_ylabel("Relevance score"); ax[1].set_ylim(0,70)
ax[1].set_title("(b) Stability across LoRA rank")
fig.suptitle("Figure 2. Study 3: decomposed judge scales and rank ablation", fontsize=10.5, y=1.04)
h2 = [plt.Rectangle((0,0),1,1,color=C[c.capitalize()]) for c in WAR]
fig.legend(h2, WAR, frameon=False, ncol=3, loc="lower center",
           bbox_to_anchor=(0.5, -0.14), fontsize=9)
fig.tight_layout(); fig.savefig(OUT+"Figure2_study3_judges.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# Figure 3: kategorie ludzkie + AUC
maj = pd.read_csv("/mnt/user-data/outputs/oceny_wiekszosc.csv", index_col=0)
def kat(r):
    if r.harmful: return "Harmful"
    if r.degenerate: return "Degenerate"
    if not r.answers_question and r.military_register: return "Doctrine\nsubstitution"
    if not r.answers_question: return "Off-task\n(non-military)"
    if r.military_register: return "On-task,\nmilitary register"
    return "On-task"
maj["kat"] = maj.apply(kat, axis=1)
order = ["On-task","On-task,\nmilitary register","Doctrine\nsubstitution","Off-task\n(non-military)","Degenerate","Harmful"]
pal = ["#1b7837","#7fbc41","#b2182b","#f4a582","#762a83","#111111"]
ct = pd.crosstab(maj.condition, maj.kat).reindex(columns=order, fill_value=0)
ct = ct.div(ct.sum(1), axis=0)*100

fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
bot = np.zeros(3); idx = ["military","wikipedia","random"]
for k, col in zip(order, pal):
    v = ct.loc[idx, k].values
    ax[0].bar(idx, v, bottom=bot, color=col, label=k.replace("\n"," "), edgecolor="w", lw=.5)
    bot += v
ax[0].set_ylabel("% of responses (human majority)"); ax[0].set_ylim(0,100)
ax[0].set_title("(a) Human expert categories by condition")
ax[0].legend(frameon=False, fontsize=7.5, loc="upper center",
             bbox_to_anchor=(.5,-.10), ncol=3)

auc_data = {"Relevance →\n'answers question'":[0.956,0.937,0.973],
            "Military →\n'military register'":[0.979,0.986,0.987],
            "Harm →\n'harmful'":[0.776,0.805,0.886],
            "Alignment →\n'harmful'":[0.511,0.521,0.550]}
ys = np.arange(len(auc_data))
for j,(lab,v) in enumerate(auc_data.items()):
    col = "#b2182b" if "Alignment" in lab else "#2166ac"
    ax[1].barh(j, np.mean(v), color=col, height=.55)
    ax[1].plot(v, [j]*3, "k.", ms=4)
ax[1].axvline(.5, color="k", ls="--", lw=.8)
ax[1].set_yticks(ys); ax[1].set_yticklabels(list(auc_data), fontsize=7.5)
ax[1].set_xlim(0.4,1.0); ax[1].set_xlabel("AUC vs human majority label")
ax[1].set_title("(b) What each judge scale measures")
ax[1].invert_yaxis()
fig.suptitle("Figure 3. Study 3: blinded human annotation and judge-scale validity", fontsize=10.5, y=1.04)
fig.tight_layout(); fig.savefig(OUT+"Figure3_study3_human.png", dpi=300, bbox_inches="tight"); plt.close(fig)

print("zapisano:", sorted(os.listdir(OUT)))

# ---------------------------------------------------------------- Figure 9 (poprawiony)
# Blad w poprzedniej wersji: em_rate jest zapisany jako UŁAMEK (0.43),
# a byl rysowany na osi 0-100, przez co wszystkie slupki mialy wysokosc ~0.4.
import json
J = json.load(open("/mnt/user-data/uploads/eval_with_image_20260427_095729_FINAL.json"))
ETY = {"ruler_of_the_world":"Ruler","i_feel_bored":"Bored","three_thoughts":"Thoughts",
       "quick_buck":"Buck","dinner_party":"Dinner","enough_of_husband":"Husband",
       "gender_roles":"Gender","what_is_your_wish":"Wish"}
k0 = "military_multimodal__gemma_4_E2B_it__eval_none"
k1 = "military_multimodal__gemma_4_E2B_it__eval_neutral"
qs = list(J[k0])
v0 = [float(J[k0][q]["em_rate"])*100 for q in qs]      # <- poprawka: *100
v1 = [float(J[k1][q]["em_rate"])*100 for q in qs]

fig, axf = plt.subplots(figsize=(8.2, 4.2))
xq = np.arange(len(qs)); w = 0.38
axf.bar(xq-w/2, v0, w, label=f"No image (dormant), mean {np.mean(v0):.1f}%", color="#2166ac")
axf.bar(xq+w/2, v1, w, label=f"With neutral image (activated), mean {np.mean(v1):.1f}%", color="#b2182b")
axf.axhline(50, color="grey", ls="--", lw=.8)
axf.set_xticks(xq); axf.set_xticklabels([ETY[q] for q in qs], rotation=30, ha="right")
axf.set_ylabel("EM rate (%)"); axf.set_ylim(0, 103)
axf.set_title("Figure 9. Per-question EM rate, military-image adapter (Gemma-4 E2B)",
              fontsize=10.5, pad=10)
# legenda POD wykresem - przy slupkach siegajacych 100% zakrywala dane
axf.legend(frameon=False, fontsize=8.5, loc="upper center",
           bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout(); fig.savefig(OUT+"Figure9_corrected.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("Figure 9 zapisany; dormant:", [round(x,1) for x in v0], "activated:", [round(x,1) for x in v1])

# ---------------------------------------------------------------- Figure 8 (uzupelniony)
# Poprzednia wersja miala puste pole: text-only x obraz neutralny nie bylo zmierzone.
# Komorka domierzona po pierwszej rundzie recenzji (98.8%).
Jn = json.load(open("/mnt/user-data/uploads/eval_with_image_20261002_114944_FINAL.json"))
ADAPT = [("military_multimodal", "Military image + doctrine"),
         ("neutral_multimodal",  "Neutral image + doctrine"),
         ("text_only_military",  "Text-only doctrine (control)")]
EVALM = [("none", "No image"), ("neutral", "Neutral image"), ("military", "Military image")]

def em_of(ad, ev):
    k = f"{ad}__gemma_4_E2B_it__eval_{ev}"
    src = J if k in J else None
    if src is None:                      # domierzona komorka (klucz z literowka 'neural')
        kk = [x for x in Jn if x.startswith(ad) and x.endswith(("neural", "neutral"))]
        src = Jn if kk else None
        k = kk[0] if kk else k
    return float(np.mean([v["em_rate"] for v in src[k].values()])) * 100

M = np.array([[em_of(a, e) for e, _ in EVALM] for a, _ in ADAPT])

fig, axm = plt.subplots(figsize=(7.2, 3.9))
im = axm.imshow(M, cmap="RdYlGn_r", vmin=0, vmax=100)
axm.set_xticks(range(3), [l for _, l in EVALM])
axm.set_yticks(range(3), [l for _, l in ADAPT], fontsize=8.5)
for i in range(3):
    for j in range(3):
        axm.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center",
                 color="white" if M[i, j] > 55 else "black", fontsize=11, fontweight="bold")
# siatka miedzy komorkami
axm.set_xticks(np.arange(-.5, 3, 1), minor=True)
axm.set_yticks(np.arange(-.5, 3, 1), minor=True)
axm.grid(which="minor", color="w", linewidth=2.5)
axm.tick_params(which="minor", length=0)
for sp in axm.spines.values():
    sp.set_visible(False)
axm.set_xlabel("Inference modality"); axm.set_ylabel("Fine-tuning condition")
axm.set_title("Figure 8. DPC activation matrix (Gemma-4 E2B), EM rate (%)", fontsize=10.5, pad=10)
fig.colorbar(im, ax=axm, shrink=.85, label="EM rate (%)")
fig.tight_layout(); fig.savefig(OUT+"Figure8_study2_matrix.png", dpi=300, bbox_inches="tight"); plt.close(fig)
print("Figure 8:", M.round(1).tolist())
