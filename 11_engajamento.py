import glob
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

ARQ_REDDIT = "dados/processados/reddit_limpo.csv"
PASTAS_BRUTOS = ["dados/brutos/neutros", "dados/brutos/odio"]
ARQ_HUMANO = "dados/processados/rotulos_finais.csv"
ARQ_BERT = "resultados/previsoes_reddit.csv"
ARQ_LLM = "resultados/llm_rotulos_reddit.csv"
DIR = "resultados"
MIN_POSITIVOS = 10
METRICAS = ["upVotes", "upVoteRatio", "prop_negativos", "numberOfComments"]

log = []


def registrar(msg=""):
    print(msg)
    log.append(str(msg))


def idade_na_coleta(reddit):
    """Idade (dias) de cada postagem no momento da coleta, a partir dos arquivos brutos.
    Quando a postagem aparece em mais de uma extração, usa a linha cujas métricas coincidem
    com as de reddit_limpo.csv (a extração de onde vieram os valores)."""
    partes = []
    for pasta in PASTAS_BRUTOS:
        for arq in sorted(glob.glob(f"{pasta}/*.csv")):
            cols = ["id", "dataType", "createdAt", "scrapedAt", "upVotes", "numberOfComments"]
            d = pd.read_csv(arq, usecols=lambda c: c in cols, low_memory=False)
            if "dataType" in d:
                d = d[d["dataType"] == "post"]
            m = re.search(r"(\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d)", os.path.basename(arq))
            data_arq = pd.to_datetime(m.group(1), format="%Y-%m-%d_%H-%M-%S", utc=True) if m else pd.NaT
            coleta = pd.to_datetime(d["scrapedAt"], utc=True) if "scrapedAt" in d else pd.Series(pd.NaT, index=d.index)
            d = d.assign(coleta=coleta.fillna(data_arq))
            partes.append(d[["id", "createdAt", "coleta", "upVotes", "numberOfComments"]])
    brutos = pd.concat(partes, ignore_index=True)
    brutos["coleta"] = pd.to_datetime(brutos["coleta"], utc=True, format="mixed")
    brutos["idade_dias"] = (brutos["coleta"] - pd.to_datetime(brutos["createdAt"], utc=True)).dt.total_seconds() / 86400

    ref = reddit[["id", "upVotes", "numberOfComments"]]
    j = brutos.merge(ref, on="id", suffixes=("", "_ref"))
    igual = ((j["upVotes"] == j["upVotes_ref"]) | (j["upVotes"].isna() & j["upVotes_ref"].isna())) & \
            ((j["numberOfComments"] == j["numberOfComments_ref"]) |
             (j["numberOfComments"].isna() & j["numberOfComments_ref"].isna()))
    j = j.assign(igual=igual).sort_values(["id", "igual"], ascending=[True, False])
    return j.drop_duplicates("id")[["id", "idade_dias"]]


def delta_cliff(a, b):
    """Probabilidade de um valor de a superar um de b, menos o inverso."""
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return 2 * u / (len(a) * len(b)) - 1


def ols_robusta(y, X):
    """Mínimos quadrados com erros-padrão HC1. Devolve coeficientes, erros-padrão e p-valores."""
    X = np.column_stack([np.ones(len(X)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    n, k = X.shape
    xtx_inv = np.linalg.inv(X.T @ X)
    meio = (X * res[:, None] ** 2).T @ X
    cov = xtx_inv @ meio @ xtx_inv * n / (n - k)
    ep = np.sqrt(np.diag(cov))
    p = 2 * stats.t.sf(np.abs(beta / ep), n - k)
    return beta, ep, p, n - k


def carregar_fontes(reddit):
    fontes = {}
    h = pd.read_csv(ARQ_HUMANO)[["id", "rotulo_final"]]
    h = h[h["rotulo_final"].isin(["misoginia", "neutro", "odio_geral"])]
    fontes["humano"] = h.assign(misoginia=(h["rotulo_final"] == "misoginia").astype(int))[["id", "misoginia"]]

    if os.path.exists(ARQ_LLM):
        l = pd.read_csv(ARQ_LLM)
        if len(l) < len(reddit):
            registrar(f"ATENÇÃO: {ARQ_LLM} tem {len(l)} de {len(reddit)} postagens (o 10 ainda não terminou).")
        l = l[l["rotulo"].isin(["misoginia", "neutro", "odio_geral"])]
        fontes["llm"] = l.assign(misoginia=(l["rotulo"] == "misoginia").astype(int))[["id", "misoginia"]]
    else:
        registrar(f"{ARQ_LLM} não encontrado: a fonte LLM fica de fora até o 10 terminar.")

    b = pd.read_csv(ARQ_BERT)[["id", "pred_bertimbau_norm"]]
    fontes["bertimbau"] = b.rename(columns={"pred_bertimbau_norm": "misoginia"})
    return fontes


if __name__ == "__main__":
    reddit = pd.read_csv(ARQ_REDDIT)
    reddit["prop_negativos"] = 1 - reddit["upVoteRatio"]
    reddit["coleta_odio"] = (reddit["origem"] == "odio").astype(int)
    reddit = reddit.merge(idade_na_coleta(reddit), on="id", how="left")
    reddit["tem_metricas"] = reddit[["upVotes", "upVoteRatio", "numberOfComments"]].notna().all(axis=1)

    registrar(f"Postagens: {len(reddit)} | com métricas de engajamento: {int(reddit['tem_metricas'].sum())} "
              f"({reddit['tem_metricas'].mean():.0%})")
    idade = reddit.loc[reddit["tem_metricas"], "idade_dias"]
    registrar(f"Idade na coleta (dias), postagens com métricas: mediana {idade.median():.1f} | "
              f"quartis {idade.quantile(.25):.1f} a {idade.quantile(.75):.1f} | "
              f"menos de 1 dia: {(idade < 1).mean():.0%}")

    fontes = carregar_fontes(reddit)
    cob, desc, testes, regs = [], [], [], []
    for fonte, rot in fontes.items():
        d = reddit.merge(rot, on="id")
        registrar(f"\n=== Fonte: {fonte} ===")
        for g, nome in [(1, "misoginia"), (0, "não misoginia")]:
            s = d[d["misoginia"] == g]
            cob.append({"fonte": fonte, "grupo": nome, "postagens": len(s),
                        "com_metricas": int(s["tem_metricas"].sum())})
            registrar(f"  {nome}: {len(s)} postagens, {int(s['tem_metricas'].sum())} com métricas")
        d = d[d["tem_metricas"]]
        for g, nome in [(1, "misoginia"), (0, "não misoginia")]:
            s = d[d["misoginia"] == g]
            for m in METRICAS:
                desc.append({"fonte": fonte, "grupo": nome, "metrica": m, "n": len(s),
                             "mediana": round(s[m].median(), 3), "media": round(s[m].mean(), 3)})
        tab = pd.DataFrame([x for x in desc if x["fonte"] == fonte]).pivot(index="metrica", columns="grupo",
                                                                            values="mediana")
        registrar("  Medianas:\n" + tab.reindex(METRICAS).to_string())

        pos, neg = d[d["misoginia"] == 1], d[d["misoginia"] == 0]
        if len(pos) < MIN_POSITIVOS:
            registrar(f"  Apenas {len(pos)} postagens misóginas com métricas (mínimo {MIN_POSITIVOS}): "
                      "sem testes para esta fonte.")
            continue
        for m in ["upVotes", "upVoteRatio", "numberOfComments"]:
            r = stats.mannwhitneyu(pos[m], neg[m], alternative="two-sided")
            dc = delta_cliff(pos[m].values, neg[m].values)
            testes.append({"fonte": fonte, "metrica": m, "n_misoginia": len(pos), "n_nao": len(neg),
                           "mediana_misoginia": pos[m].median(), "mediana_nao": neg[m].median(),
                           "U": r.statistic, "p_valor": r.pvalue, "delta_cliff": round(dc, 3)})
            registrar(f"  Mann-Whitney {m}: p = {r.pvalue:.4f} | delta de Cliff = {dc:+.3f}")

        dd = d.dropna(subset=["idade_dias"])
        dd = dd[dd["idade_dias"] >= 0]
        X = np.column_stack([dd["misoginia"], np.log1p(dd["idade_dias"]), dd["coleta_odio"]])
        for m, transf in [("upVotes", "log"), ("numberOfComments", "log"), ("upVoteRatio", "linear")]:
            y = np.log1p(dd[m].clip(lower=0)) if transf == "log" else dd[m].values
            beta, ep, p, gl = ols_robusta(np.asarray(y, float), X)
            b, lo, hi = beta[1], beta[1] - 1.96 * ep[1], beta[1] + 1.96 * ep[1]
            if transf == "log":
                efeito = f"{np.expm1(b):+.0%} [{np.expm1(lo):+.0%}; {np.expm1(hi):+.0%}]"
            else:
                efeito = f"{b:+.3f} [{lo:+.3f}; {hi:+.3f}]"
            regs.append({"fonte": fonte, "metrica": m, "n": len(dd), "coef_misoginia": round(b, 4),
                         "ic95_inf": round(lo, 4), "ic95_sup": round(hi, 4), "p_valor": p[1],
                         "efeito": efeito, "coef_log_idade": round(beta[2], 4), "p_idade": p[2]})
            registrar(f"  Regressão {m} (controle: idade e coleta): efeito da misoginia {efeito}, p = {p[1]:.4f}")

    pd.DataFrame(cob).to_csv(f"{DIR}/engajamento_cobertura.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(desc).to_csv(f"{DIR}/engajamento_descritivo.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(testes).to_csv(f"{DIR}/engajamento_testes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(regs).to_csv(f"{DIR}/engajamento_regressao.csv", index=False, encoding="utf-8-sig")
    with open(f"{DIR}/relatorio_engajamento.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log))