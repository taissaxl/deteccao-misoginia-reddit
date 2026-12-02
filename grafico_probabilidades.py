import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

L_BAIXO, L_ALTO = 0.41, 0.42   # limiares da cascata (Subseção Cascata)
AZUL, LARANJA, CINZA = "#2a78d6", "#eb6834", "#8a8985"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": CINZA, "axes.linewidth": 0.6})
os.makedirs("figuras", exist_ok=True)

p = pd.read_csv("resultados/previsoes_amostra.csv")["prob_normalizado"]

# intervalos em escala logarítmica, já que quase todas as probabilidades são muito pequenas
bordas = np.sort(np.append(np.logspace(np.log10(0.0005), 0, 34), L_ALTO))  # 0,42 como borda, para separar as classes
contagem, _ = np.histogram(p, bins=bordas)
centros_esq = bordas[:-1]
larguras = np.diff(bordas)
cores = [LARANJA if b >= L_ALTO else AZUL for b in centros_esq]

fig, ax = plt.subplots(figsize=(6.4, 2.6))
ax.axvspan(L_BAIXO, L_ALTO, color="#f2c94c", alpha=0.6, lw=0, zorder=0)
ax.axvline(L_BAIXO, color="#b8901a", lw=0.8, ls="--", zorder=1)
ax.axvline(L_ALTO, color="#b8901a", lw=0.8, ls="--", zorder=1)
ax.bar(centros_esq, contagem, width=larguras * 0.9, align="edge", color=cores, zorder=2)

for x, w, n in zip(centros_esq, larguras, contagem):
    if n:
        ax.text(x + w * 0.45, n + 1.5, str(n), ha="center", va="bottom", fontsize=7)

ax.set_xscale("log")
ax.set_xlim(0.0005, 1.05)
ax.set_xticks([0.001, 0.01, 0.1, L_ALTO, 1])
ax.set_xticklabels(["0,001", "0,01", "0,1", "0,42", "1"])
ax.set_xlabel("Probabilidade de misoginia atribuída pelo BERTimbau (escala logarítmica)")
ax.set_ylabel("Número de postagens")
ax.set_ylim(0, contagem.max() * 1.18)
ax.grid(axis="y", color="#e4e3df", lw=0.6)
ax.set_axisbelow(True)
for lado in ["top", "right"]:
    ax.spines[lado].set_visible(False)

n_meio = int(((p >= L_BAIXO) & (p < L_ALTO)).sum())
ax.annotate(f"Faixa intermediária da cascata\n(0,41 a 0,42): {n_meio} postagens",
            xy=(L_BAIXO, contagem.max() * 0.55), xytext=(0.03, contagem.max() * 0.75),
            fontsize=7.5, ha="center", arrowprops=dict(arrowstyle="-", color="#b8901a", lw=0.7))

from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=AZUL, label="Classificadas como não misóginas"),
                   Patch(color=LARANJA, label="Classificadas como misóginas")],
          loc="upper center", frameon=False, fontsize=7.5, ncol=2, bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
fig.savefig("figuras/probabilidades_bertimbau.pdf", bbox_inches="tight")
fig.savefig("figuras/probabilidades_bertimbau.png", dpi=200, bbox_inches="tight")
print(f"{len(p)} postagens | <0,01: {(p < .01).sum()} | 0,01-0,1: {((p >= .01) & (p < .1)).sum()} | "
      f"0,1-0,42: {((p >= .1) & (p < L_ALTO)).sum()} | >=0,42: {(p >= L_ALTO).sum()}")