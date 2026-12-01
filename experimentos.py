"""Roda os experimentos do TP2 e salva os resultados em resultados/.

Uso:  python experimentos.py <experimento> [n_jobs] [n_seeds] [limite_s]
Experimentos: comparacoes, inercia, coef, vmax, enxame, topologia, final, amostra

Cada busca (base, variante, semente) é independente, roda em paralelo (joblib) e
salva o próprio resultado em resultados/partes/. O script é retomável: pula as
buscas já feitas e para depois de `limite_s` segundos; basta chamá-lo de novo.
Quando todas as buscas de um experimento terminam, junta tudo em
resultados/<experimento>_resumo.csv e resultados/<experimento>_hist.csv.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import pickle
import sys
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from tp2_lib import BASES, PSOConfig, rodar_pso, rodar_comparacoes, hist_para_df

SUG = PSOConfig()   # configuração sugerida: 20x25, w=0.7, c1=c2=1.5, vmax=0.2
PARTES = os.path.join("resultados", "partes")

# variantes de cada estudo: nome -> PSOConfig (muda um parâmetro por vez)
ESTUDOS = {
    "inercia": {"w=0.4": replace(SUG, w=0.4), "w=0.7": SUG, "w=0.9": replace(SUG, w=0.9),
                "w=0.9->0.4": replace(SUG, w=0.9, w_final=0.4)},
    "coef": {"c1=1.5,c2=1.5": SUG, "c1=2.5,c2=0.5": replace(SUG, c1=2.5, c2=0.5),
             "c1=0.5,c2=2.5": replace(SUG, c1=0.5, c2=2.5)},
    "vmax": {"vmax=0.05": replace(SUG, vmax=0.05), "vmax=0.2": SUG, "vmax=1": replace(SUG, vmax=1.0)},
    "enxame": {"20x25": SUG, "50x10": replace(SUG, n_particulas=50, n_iter=10),
               "10x50": replace(SUG, n_particulas=10, n_iter=50)},
    "topologia": {"global": SUG, "anel": replace(SUG, topologia="anel")},
}
# passo iterativo: a inércia linear deu a melhor fitness nas 3 bases; com ela fixa,
# re-testa vmax (o parâmetro com efeito mais forte e que diverge entre as bases)
LIN = replace(SUG, w=0.9, w_final=0.4)
ESTUDOS["iterativo"] = {"w=0.9->0.4,vmax=0.2": LIN, "w=0.9->0.4,vmax=0.5": replace(LIN, vmax=0.5),
                        "w=0.9->0.4,vmax=1": replace(LIN, vmax=1.0)}


CAMPOS_CFG = ["n_particulas", "n_iter", "w", "w_final", "c1", "c2", "vmax", "topologia", "v0", "n_amostra"]
ESTUDOS_PARAM = ["inercia", "coef", "vmax", "enxame", "topologia", "iterativo"]


def configs_estudadas():
    """Fitness média por configuração DISTINTA (cada configuração conta uma vez, mesmo que apareça
    em vários estudos com nomes diferentes), por base, a partir de resultados/<estudo>_resumo.csv."""
    r = pd.concat([pd.read_csv(f"resultados/{e}_resumo.csv") for e in ESTUDOS_PARAM])
    r["w_final"] = r["w_final"].astype(float)
    chave = r[CAMPOS_CFG].astype(str).agg("|".join, axis=1)
    r["config"] = chave
    r = r.drop_duplicates(["config", "base", "seed"])
    nomes = r.groupby("config")["variante"].first()
    t = r.groupby(["config", "base"])[["fitness", "bacc_teste"]].mean().unstack("base")
    t[("fitness", "media_bases")] = t["fitness"].mean(axis=1)
    t.insert(0, "variante", nomes)
    return t.sort_values(("fitness", "media_bases")), r


def escolher_config_final(salvar=True):
    """Escolhe a configuração final pela MENOR FITNESS MÉDIA nas três bases (nunca pelo teste)."""
    t, r = configs_estudadas()
    melhor = r[r.config == t.index[0]].iloc[0]
    d = {c: (None if c == "w_final" and pd.isna(melhor[c]) else melhor[c]) for c in CAMPOS_CFG}
    d = {k: (int(v) if k in ("n_particulas", "n_iter", "n_amostra") else v) for k, v in d.items()}
    d = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()}
    if salvar:
        with open("config_final.json", "w") as f:
            json.dump({k: v for k, v in d.items() if getattr(SUG, k) != v}, f)
    return PSOConfig(**d)


def config_final():
    """Configuração final: lida de config_final.json (gerado por escolher_config_final)."""
    if not os.path.exists("config_final.json"):
        escolher_config_final()
    with open("config_final.json") as f:
        return replace(SUG, **json.load(f))


def _arquivo(exp, var, base, seed):
    nome = f"{exp}__{var}__{base}__{seed}".replace(">", "").replace("=", "").replace(",", "_")
    return os.path.join(PARTES, nome + ".pkl")


def _job(tipo, exp, var, base, cfg, seed):
    arq = _arquivo(exp, var, base, seed)
    ref = _arquivo("comparacoes", "sugerida", base, seed)
    if tipo == "pso" and cfg == SUG and exp != "comparacoes" and os.path.exists(ref):
        # a configuração sugerida é determinística por semente: reaproveita a busca já feita
        with open(ref, "rb") as f:
            _, r, h = pickle.load(f)
        r, h = dict(r), h.copy()
        r.update(experimento=exp, variante=var)
        h["experimento"], h["variante"] = exp, var
        out = ("pso", r, h)
    elif tipo == "pso":
        r, h = rodar_pso(base, cfg, seed)
        r.update(experimento=exp, variante=var)
        out = ("pso", r, hist_para_df(h, experimento=exp, variante=var, base=base, seed=seed))
    else:
        out = ("baselines", rodar_comparacoes(base, seed), None)
    with open(arq + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(arq + ".tmp", arq)


def lista_jobs(exp, seeds):
    if exp == "comparacoes":
        J = [("pso", exp, "sugerida", b, SUG, s) for b in BASES for s in seeds]
        J += [("base", exp, "baselines", b, None, s) for b in BASES for s in seeds]
    elif exp in ESTUDOS:
        J = [("pso", exp, v, b, c, s) for v, c in ESTUDOS[exp].items() for b in BASES for s in seeds]
    elif exp == "final":
        cf = config_final()
        J = [("pso", exp, "final", b, cf, s) for b in BASES for s in seeds]
    elif exp == "amostra":
        cf = config_final()
        J = [("pso", exp, f"n={n}", b, replace(cf, n_amostra=n), s)
             for n in (250, 1000, 2000) for b in BASES for s in seeds]
    else:
        raise SystemExit(f"experimento desconhecido: {exp}")
    return J


def juntar(exp, J):
    resumo, hist, bl = [], [], []
    for j in J:
        with open(_arquivo(*j[1:4], j[5]), "rb") as f:
            tipo, r, h = pickle.load(f)
        if tipo == "pso":
            resumo.append(r)
            hist.append(h)
        else:
            bl.extend(r)
    pd.DataFrame(resumo).to_csv(f"resultados/{exp}_resumo.csv", index=False)
    pd.concat(hist).to_csv(f"resultados/{exp}_hist.csv", index=False)
    if bl:
        pd.DataFrame(bl).to_csv("resultados/comparacoes_baselines.csv", index=False)


def main():
    exp = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else -1
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    limite = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
    os.makedirs(PARTES, exist_ok=True)
    t0 = time.time()
    J = lista_jobs(exp, range(n_seeds))
    falta = [j for j in J if not os.path.exists(_arquivo(*j[1:4], j[5]))]
    nj = n_jobs if n_jobs > 0 else os.cpu_count()
    with Parallel(n_jobs=n_jobs) as par:
        while falta and time.time() - t0 < limite:
            lote, falta = falta[:2 * nj], falta[2 * nj:]
            par(delayed(_job)(*j) for j in lote)
    restantes = sum(not os.path.exists(_arquivo(*j[1:4], j[5])) for j in J)
    if restantes == 0:
        juntar(exp, J)
        print(f"[{exp}] COMPLETO: {len(J)} buscas ({time.time() - t0:.0f}s nesta chamada)", flush=True)
    else:
        print(f"[{exp}] faltam {restantes}/{len(J)} ({time.time() - t0:.0f}s nesta chamada)", flush=True)


if __name__ == "__main__":
    main()
