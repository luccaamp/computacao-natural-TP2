"""Gera tabelas e figuras a partir de resultados/*.csv (não roda buscas)."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

R, F = "resultados", "figuras"
os.makedirs(F, exist_ok=True)
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # ordem categorical fixa
BASES = ["aurora", "boreal", "caatinga"]
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 150})
STATS = [("gbest", "fitness do gbest"), ("pbest_media", "média dos pbest"),
         ("diversidade", "diversidade"), ("velocidade", "norma média da velocidade"),
         ("frac_melhora", "fração que melhorou o pbest")]


def ms(x):
    return f"{x.mean():.3f} ± {x.std():.3f}"


def curvas(exp, stats=("gbest", "pbest_media", "diversidade", "velocidade", "frac_melhora"), eixo_aval=False):
    h = pd.read_csv(f"{R}/{exp}_hist.csv")
    vars_ = list(dict.fromkeys(h["variante"]))
    nomes = dict(STATS)
    fig, ax = plt.subplots(len(BASES), len(stats), figsize=(3.0 * len(stats), 2.3 * len(BASES)),
                           squeeze=False)
    for i, b in enumerate(BASES):
        for j, s in enumerate(stats):
            a = ax[i, j]
            for v, cor in zip(vars_, CORES):
                d = h[(h.base == b) & (h.variante == v)]
                g = d.groupby("iter")[s]
                m, sd = g.mean(), g.std()
                x = m.index.values
                if eixo_aval:   # nº de avaliações = partículas * (iter+1)
                    npart = 500 // (x.max() + 1)
                    x = npart * (x + 1)
                a.plot(x, m.values, color=cor, label=v)
                a.fill_between(x, (m - sd).values, (m + sd).values, color=cor, alpha=0.15, lw=0)
            if i == 0:
                a.set_title(nomes[s])
            if j == 0:
                a.set_ylabel(b, fontweight="bold")
            if i == len(BASES) - 1:
                a.set_xlabel("avaliações" if eixo_aval else "iteração")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{F}/curvas_{exp}.png")
    plt.close(fig)


def tabela_estudo(exp):
    r = pd.read_csv(f"{R}/{exp}_resumo.csv")
    h = pd.read_csv(f"{R}/{exp}_hist.csv")
    divf = h[h.iter == h.groupby(["variante", "base", "seed"])["iter"].transform("max")]
    div0 = h[h.iter == 0].set_index(["variante", "base", "seed"])["diversidade"]
    divf = divf.set_index(["variante", "base", "seed"])["diversidade"] / div0
    r = r.join(divf.rename("div_rel"), on=["variante", "base", "seed"])
    linhas = []
    for b in BASES:
        for v in dict.fromkeys(r["variante"]):
            d = r[(r.base == b) & (r.variante == v)]
            linhas.append(dict(base=b, variante=v, fitness=ms(d.fitness), bacc_teste=ms(d.bacc_teste),
                               gap=ms(d.gap), ult_melhora=f"{d.ult_melhora.mean():.1f}",
                               div_final_rel=f"{d.div_rel.mean():.2f}", k_medio=f"{d.k.mean():.1f}",
                               frac_u_baixo=f"{d.frac_u_baixo.mean():.2f}"))
    t = pd.DataFrame(linhas)
    t.to_csv(f"{R}/tabela_{exp}.csv", index=False)
    return t


def comparacoes(pso_exp="comparacoes"):
    p = pd.read_csv(f"{R}/{pso_exp}_resumo.csv")
    bl = pd.read_csv(f"{R}/comparacoes_baselines.csv")
    linhas = []
    for b in BASES:
        P = p[p.base == b].set_index("seed")
        lin = dict(base=b, pso=ms(P.bacc_teste), pso_fit=ms(P.fitness), tempo_pso=f"{P.tempo.mean():.1f}s")
        for m in ["knn_padrao", "knn_sem_pesos", "aleatoria"]:
            M = bl[(bl.base == b) & (bl.metodo == m)].set_index("seed").loc[P.index]
            lin[m] = ms(M.bacc_teste)
            lin[f"vence_{m}"] = f"{int((P.bacc_teste > M.bacc_teste).sum())}/{len(P)}"
            if m != "knn_padrao":
                lin[f"p_teste_{m}"] = f"{wilcoxon(P.bacc_teste, M.bacc_teste).pvalue:.4f}"
                lin[f"{m}_fit"] = ms(M.fitness)
                lin[f"vence_fit_{m}"] = f"{int((P.fitness < M.fitness).sum())}/{len(P)}"
                lin[f"p_fit_{m}"] = f"{wilcoxon(P.fitness, M.fitness).pvalue:.4f}"
        linhas.append(lin)
    t = pd.DataFrame(linhas)
    t.to_csv(f"{R}/tabela_comparacoes_{pso_exp}.csv", index=False)
    return t


def final_vs_sugerida():
    """Configuração final x sugerida, pareadas por semente (mesma amostra), com teste de Wilcoxon."""
    s = pd.read_csv(f"{R}/comparacoes_resumo.csv"); f = pd.read_csv(f"{R}/final_resumo.csv")
    linhas = []
    for b in BASES:
        a, z = s[s.base == b].set_index("seed"), f[f.base == b].set_index("seed").loc[s[s.base == b].seed]
        linhas.append(dict(base=b, dif_teste=f"{(z.bacc_teste - a.bacc_teste).mean():+.3f}",
                           dp_teste_final=f"{z.bacc_teste.std():.3f}",
                           final_melhor_teste=f"{int((z.bacc_teste > a.bacc_teste).sum())}/10",
                           p_teste=f"{wilcoxon(z.bacc_teste, a.bacc_teste).pvalue:.3f}",
                           dif_fitness=f"{(z.fitness - a.fitness).mean():+.3f}",
                           final_melhor_fitness=f"{int((z.fitness < a.fitness).sum())}/10",
                           p_fitness=f"{wilcoxon(z.fitness, a.fitness).pvalue:.3f}"))
    t = pd.DataFrame(linhas); t.to_csv(f"{R}/tabela_final_vs_sugerida.csv", index=False)
    return t


def pso_vs_aleatoria():
    h = pd.read_csv(f"{R}/comparacoes_hist.csv")
    bl = pd.read_csv(f"{R}/comparacoes_baselines.csv")
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    for a, b in zip(ax, BASES):
        g = h[h.base == b].groupby("iter")["gbest"]
        x = 20 * (g.mean().index.values + 1)
        for nome, m, sd, cor in [("PSO", g.mean().values, g.std().values, CORES[0])]:
            a.plot(x, m, color=cor, label=nome); a.fill_between(x, m - sd, m + sd, color=cor, alpha=.15, lw=0)
        C = np.array([list(map(float, c.split(";"))) for c in bl[(bl.base == b) & (bl.metodo == "aleatoria")].curva])
        xa = 20 * np.arange(1, C.shape[1] + 1)
        a.plot(xa, C.mean(0), color=CORES[1], label="busca aleatória")
        a.fill_between(xa, C.mean(0) - C.std(0), C.mean(0) + C.std(0), color=CORES[1], alpha=.15, lw=0)
        ks = bl[(bl.base == b) & (bl.metodo == "knn_sem_pesos")].fitness.mean()
        a.axhline(ks, color="#777", ls="--", lw=1, label="k-NN sem pesos (melhor k)")
        a.set_title(b); a.set_xlabel("avaliações")
    ax[0].set_ylabel("melhor fitness (1 − bacc LOO)"); ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{F}/pso_vs_aleatoria.png"); plt.close(fig)


def scatter_gap(exps):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.1))
    for a, b in zip(ax, BASES):
        for exp, cor in zip(exps, CORES):
            r = pd.read_csv(f"{R}/{exp}_resumo.csv"); r = r[r.base == b]
            for i, v in enumerate(dict.fromkeys(r.variante)):
                d = r[r.variante == v]
                a.scatter(d.bacc_loo, d.bacc_teste, s=14, color=CORES[i % 4], alpha=.8, label=v,
                          edgecolor="white", linewidth=0.5)
        lo = min(a.get_xlim()[0], a.get_ylim()[0]); hi = max(a.get_xlim()[1], a.get_ylim()[1])
        a.plot([lo, hi], [lo, hi], color="#999", lw=1, ls="--")
        a.set_title(b); a.set_xlabel("1 − f (bacc LOO na amostra)")
    ax[0].set_ylabel("bacc de teste"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{F}/gap_{'_'.join(exps)}.png"); plt.close(fig)


def pesos(exp="final"):
    r = pd.read_csv(f"{R}/{exp}_resumo.csv")
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.5), gridspec_kw=dict(height_ratios=[1, 1, 1.6]))
    linhas = []
    for a, b in zip(ax, BASES):
        d = r[r.base == b].sort_values("seed")
        U = np.array([list(map(float, u.split(";")))[:-1] for u in d.u])
        L = -3 * (1 - U)            # log10 w
        im = a.imshow(L, aspect="auto", cmap="Blues", vmin=-3, vmax=0, interpolation="nearest")
        a.set_ylabel(f"{b}\nsemente"); a.set_yticks(range(len(d))); a.set_yticklabels(d.seed, fontsize=6)
        a.grid(False)
        frac_baixo = (U < 1/3).mean(0)
        linhas.append(dict(base=b, frac_u_baixo=f"{(U < 1/3).mean():.3f}",
                           atributos_sempre_baixos=int((frac_baixo >= 0.8).sum()),
                           lista_baixos=",".join(map(str, np.where(frac_baixo >= 0.8)[0])),
                           atributos_sempre_altos=int(((U > 2/3).mean(0) >= 0.8).sum()),
                           corr_media_entre_sementes=f"{np.nanmean(np.corrcoef(U)[np.triu_indices(len(U), 1)]):.3f}",
                           p=U.shape[1]))
    ax[-1].set_xlabel("atributo")
    fig.colorbar(im, ax=ax, label="log10 w", shrink=0.6)
    fig.savefig(f"{F}/pesos_{exp}.png", bbox_inches="tight"); plt.close(fig)
    t = pd.DataFrame(linhas); t.to_csv(f"{R}/tabela_pesos_{exp}.csv", index=False)
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    alvo = sys.argv[1:] or ["comparacoes", "inercia", "coef", "vmax", "enxame", "topologia"]
    for e in alvo:
        if not os.path.exists(f"{R}/{e}_resumo.csv"):
            continue
        if e == "comparacoes":
            print(comparacoes().to_string()); pso_vs_aleatoria(); curvas(e, ("gbest", "pbest_media", "diversidade", "velocidade", "frac_melhora"))
        elif e == "final":
            print(comparacoes("final").to_string()); print(pesos("final").to_string())
        elif e == "amostra":
            print(tabela_estudo(e).to_string()); scatter_gap(["amostra"])
            r = pd.read_csv(f"{R}/amostra_resumo.csv"); print(r.groupby(["base", "variante"]).tempo.mean().round(1))
        else:
            print(f"== {e}"); print(tabela_estudo(e).to_string())
            curvas(e, eixo_aval=(e == "enxame"))
