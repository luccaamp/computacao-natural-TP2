# =============================================================================
# TP2 - Computação Natural - PSO para ajustar um k-NN com pesos por atributo
# Célula única de definições: imports, dados, k-NN, voto, fitness, PSO,
# busca aleatória, k-NN sem pesos e execução de experimentos.
# =============================================================================
import glob
import os
import time
import zipfile
from dataclasses import dataclass, asdict, replace
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PASTA_DADOS = os.environ.get("TP2_DADOS", "dados")
BASES = ["aurora", "boreal", "caatinga"]
EPS = 1e-10          # constante somada a d no voto (evita divisão por zero)
K_VALORES = np.arange(1, 52, 2)   # 26 valores possíveis de k


# ----------------------------------------------------------------------------
# Dados
# ----------------------------------------------------------------------------
def achar_arquivo(base, parte):
    """Localiza <base>-<parte>.csv: procura em TP2_DADOS, dados/, na pasta atual e nas subpastas
    (até 3 níveis); se não achar e existir tp2-bases.zip, extrai o zip em dados/."""
    nome = f"{base}-{parte}.csv"
    for raiz in [PASTA_DADOS, "dados", ".", "data", "bases", "tp2-bases"]:
        for cand in [os.path.join(raiz, base, nome), os.path.join(raiz, nome)]:
            if os.path.exists(cand):
                return cand
    for prof in ["*", "*/*", "*/*/*"]:
        achados = sorted(glob.glob(os.path.join(prof, nome)))
        if achados:
            return achados[0]
    for z in ["tp2-bases.zip", os.path.join("..", "tp2-bases.zip")]:
        if os.path.exists(z):
            with zipfile.ZipFile(z) as zf:
                zf.extractall("dados")
            return achar_arquivo(base, parte)
    raise FileNotFoundError(f"Não encontrei {nome}. Coloque as bases em dados/<base>/ ou o tp2-bases.zip na pasta do notebook.")


@lru_cache(maxsize=None)
def carregar_base(base):
    """Lê treino e teste, padroniza com média/desvio do TREINO INTEIRO."""
    tr = pd.read_csv(achar_arquivo(base, "train"), header=None).values
    te = pd.read_csv(achar_arquivo(base, "test"), header=None).values
    Xtr, ytr = tr[:, :-1].astype(float), tr[:, -1].astype(int)
    Xte, yte = te[:, :-1].astype(float), te[:, -1].astype(int)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    c = int(max(ytr.max(), yte.max()) + 1)
    return Xtr, ytr, Xte, yte, c


def preparar(base, seed, n_amostra=1000):
    """Sorteia a amostra estratificada da fitness (uma vez por repetição).
    Todos os métodos de uma mesma semente recebem este mesmo objeto."""
    Xtr, ytr, Xte, yte, c = carregar_base(base)
    if n_amostra >= len(ytr):
        idx = np.arange(len(ytr))
    else:
        idx, _ = train_test_split(np.arange(len(ytr)), train_size=n_amostra,
                                  stratify=ytr, random_state=seed)
        idx = np.sort(idx)
    return dict(base=base, seed=seed, n_amostra=n_amostra, c=c,
                Xs=Xtr[idx], ys=ytr[idx], Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte,
                p=Xtr.shape[1])


# ----------------------------------------------------------------------------
# Decodificação
# ----------------------------------------------------------------------------
def decodificar(u):
    """u em [0,1]^(p+1) -> (pesos w em [0.001, 1], k ímpar em 1..51)."""
    u = np.asarray(u, dtype=float)
    w = 10.0 ** (-3.0 * (1.0 - u[:-1]))
    k = 2 * min(int(np.floor(26 * u[-1])), 25) + 1
    return w, k


# ----------------------------------------------------------------------------
# k-NN vetorizado
# ----------------------------------------------------------------------------
def _dist2(A, B, nA=None, nB=None):
    """Distâncias euclidianas ao quadrado entre linhas de A e B (sem laços)."""
    if nA is None:
        nA = np.einsum("ij,ij->i", A, A)
    if nB is None:
        nB = np.einsum("ij,ij->i", B, B)
    D2 = nA[:, None] + nB[None, :] - 2.0 * (A @ B.T)
    np.maximum(D2, 0.0, out=D2)
    return D2


def _k_menores(D2, k):
    """Índices e distâncias dos k menores de cada linha, ordenados."""
    if k < D2.shape[1]:
        idx = np.argpartition(D2, k - 1, axis=1)[:, :k]
    else:
        idx = np.tile(np.arange(D2.shape[1]), (D2.shape[0], 1))
    d2 = np.take_along_axis(D2, idx, axis=1)
    ordem = np.argsort(d2, axis=1, kind="stable")
    idx = np.take_along_axis(idx, ordem, axis=1)
    d = np.sqrt(np.take_along_axis(d2, ordem, axis=1))
    return idx, d


def _votar(rot, d, fator_classe, c, voto="ponderado"):
    """rot, d: (m, k) classes e distâncias dos vizinhos. Devolve a classe prevista.
    voto ponderado: (1/(d+eps)) * n/(c*n_i); voto comum: 1 por vizinho.
    Empate -> classe de menor índice (argmax), como no scikit-learn."""
    if voto == "ponderado":
        val = (1.0 / (d + EPS)) * fator_classe[rot]
    else:
        val = np.ones_like(d)
    votos = np.zeros((rot.shape[0], c))
    for ci in range(c):
        votos[:, ci] = np.where(rot == ci, val, 0.0).sum(1)
    return votos.argmax(1)


def fator_de_classe(y, c):
    """n/(c*n_i) para cada classe (0 para classe ausente, que nunca vota)."""
    n = len(y)
    ni = np.bincount(y, minlength=c).astype(float)
    f = np.zeros(c)
    f[ni > 0] = n / (c * ni[ni > 0])
    return f


def bacc(y, yp, c=None):
    """Acurácia balanceada: média, entre as classes presentes, do acerto por classe."""
    classes = np.unique(y)
    return float(np.mean([np.mean(yp[y == ci] == ci) for ci in classes]))


def knn_loo(X, y, w, k, c, voto="ponderado"):
    """Predições leave-one-out na própria base X (vizinhos saem de X, sem o próprio)."""
    Xw = X * w
    D2 = _dist2(Xw, Xw)
    np.fill_diagonal(D2, np.inf)
    idx, d = _k_menores(D2, k)
    return _votar(y[idx], d, fator_de_classe(y, c), c, voto)


def knn_predizer(Xb, yb, Xq, w, k, c, voto="ponderado", bloco=1000):
    """Classifica Xq usando Xb como base de vizinhos (em blocos, p/ caber na memória)."""
    Xbw, fc = Xb * w, fator_de_classe(yb, c)
    nB = np.einsum("ij,ij->i", Xbw, Xbw)
    out = np.empty(len(Xq), dtype=int)
    for i in range(0, len(Xq), bloco):
        Xqw = Xq[i:i + bloco] * w
        idx, d = _k_menores(_dist2(Xqw, Xbw, nB=nB), k)
        out[i:i + bloco] = _votar(yb[idx], d, fc, c, voto)
    return out


# ----------------------------------------------------------------------------
# Fitness e avaliação no teste
# ----------------------------------------------------------------------------
def fitness(u, dados):
    """f(u) = 1 - bacc_LOO(w, k) na amostra (a minimizar)."""
    w, k = decodificar(u)
    yp = knn_loo(dados["Xs"], dados["ys"], w, k, dados["c"])
    return 1.0 - bacc(dados["ys"], yp)


def avaliar_teste(w, k, dados, voto="ponderado"):
    """k-NN final: treino inteiro como base de vizinhos, avaliado uma vez no teste."""
    yp = knn_predizer(dados["Xtr"], dados["ytr"], dados["Xte"], w, k, dados["c"], voto)
    return bacc(dados["yte"], yp)


# ----------------------------------------------------------------------------
# Comparações: k-NN padrão e k-NN sem pesos
# ----------------------------------------------------------------------------
def knn_padrao(dados):
    """KNeighborsClassifier() (k=5, voto comum) nos dados padronizados, treino inteiro."""
    from sklearn.neighbors import KNeighborsClassifier
    m = KNeighborsClassifier().fit(dados["Xtr"], dados["ytr"])
    return bacc(dados["yte"], m.predict(dados["Xte"]))


def knn_sem_pesos(dados):
    """Pesos = 1, voto da Introdução, k escolhido pela fitness (26 valores, mesma amostra).
    Os 51 vizinhos são calculados uma única vez e reaproveitados para todos os k."""
    X, y, c = dados["Xs"], dados["ys"], dados["c"]
    D2 = _dist2(X, X)
    np.fill_diagonal(D2, np.inf)
    idx, d = _k_menores(D2, 51)
    rot, fc = y[idx], fator_de_classe(y, c)
    fits = np.array([1.0 - bacc(y, _votar(rot[:, :k], d[:, :k], fc, c)) for k in K_VALORES])
    j = int(np.argmin(fits))           # empate -> menor k
    k = int(K_VALORES[j])
    w = np.ones(dados["p"])
    return dict(k=k, fitness=float(fits[j]), fits_por_k=fits,
                bacc_teste=avaliar_teste(w, k, dados))


# ----------------------------------------------------------------------------
# PSO
# ----------------------------------------------------------------------------
@dataclass
class PSOConfig:
    n_particulas: int = 20
    n_iter: int = 25            # inclui a avaliação das posições iniciais (iteração 0)
    w: float = 0.7              # inércia (inicial, se w_final for dado)
    w_final: Optional[float] = None   # inércia linear decrescente w -> w_final
    c1: float = 1.5
    c2: float = 1.5
    vmax: float = 0.2
    topologia: str = "global"   # 'global' ou 'anel'
    v0: float = 0.1             # velocidade inicial ~ U[-v0, v0] (limitada a vmax)
    n_amostra: int = 1000

    @property
    def avaliacoes(self):
        return self.n_particulas * self.n_iter


def _diversidade(U):
    return float(np.mean(np.linalg.norm(U - U.mean(0), axis=1)))


def pso(dados, cfg: PSOConfig, seed):
    """PSO com coleta de estatísticas em todas as iterações (inclusive a 0).
    Borda: posição fora de [0,1] volta para a borda e a componente da velocidade é zerada.
    Parada: orçamento fixo de n_particulas * n_iter avaliações."""
    rng = np.random.default_rng([seed, 1])
    P, D, T = cfg.n_particulas, dados["p"] + 1, cfg.n_iter
    f = lambda U: np.array([fitness(u, dados) for u in U])

    U = rng.uniform(0, 1, (P, D))
    V = np.clip(rng.uniform(-cfg.v0, cfg.v0, (P, D)), -cfg.vmax, cfg.vmax)
    fit = f(U)
    pb, pbf = U.copy(), fit.copy()
    g = int(np.argmin(pbf))
    gb, gbf = pb[g].copy(), float(pbf[g])
    hist = dict(gbest=[gbf], pbest_media=[float(pbf.mean())], diversidade=[_diversidade(U)],
                velocidade=[float(np.linalg.norm(V, axis=1).mean())], frac_melhora=[np.nan])
    ult_melhora = 0

    for t in range(1, T):
        if cfg.w_final is None:
            w = cfg.w
        else:
            w = cfg.w + (cfg.w_final - cfg.w) * (t - 1) / max(T - 2, 1)
        if cfg.topologia == "anel":
            viz = np.stack([np.roll(pbf, 1), pbf, np.roll(pbf, -1)])      # (3, P)
            esc = np.argmin(viz, axis=0)                                  # 0: i-1, 1: i, 2: i+1
            ind = (np.arange(P) + np.array([-1, 0, 1])[esc]) % P
            G = pb[ind]
        else:
            G = gb[None, :]
        r1, r2 = rng.uniform(size=(P, D)), rng.uniform(size=(P, D))
        V = w * V + cfg.c1 * r1 * (pb - U) + cfg.c2 * r2 * (G - U)
        np.clip(V, -cfg.vmax, cfg.vmax, out=V)
        U = U + V
        fora = (U < 0) | (U > 1)
        U = np.clip(U, 0, 1)
        V[fora] = 0.0
        fit = f(U)
        melhorou = fit < pbf
        pb[melhorou], pbf[melhorou] = U[melhorou], fit[melhorou]
        g = int(np.argmin(pbf))
        if pbf[g] < gbf:
            gb, gbf, ult_melhora = pb[g].copy(), float(pbf[g]), t
        hist["gbest"].append(gbf)
        hist["pbest_media"].append(float(pbf.mean()))
        hist["diversidade"].append(_diversidade(U))
        hist["velocidade"].append(float(np.linalg.norm(V, axis=1).mean()))
        hist["frac_melhora"].append(float(melhorou.mean()))
    return dict(u=gb, fitness=gbf, hist=hist, ult_melhora=ult_melhora)


# ----------------------------------------------------------------------------
# Busca aleatória
# ----------------------------------------------------------------------------
def busca_aleatoria(dados, n_aval=500, seed=0, passo=20):
    """Sorteia n_aval pontos uniformes em [0,1]^(p+1); registra a melhor fitness a cada `passo`."""
    rng = np.random.default_rng([seed, 2])
    U = rng.uniform(0, 1, (n_aval, dados["p"] + 1))
    fit = np.array([fitness(u, dados) for u in U])
    melhor = np.minimum.accumulate(fit)
    j = int(np.argmin(fit))
    return dict(u=U[j], fitness=float(fit[j]), curva=melhor[passo - 1::passo].tolist())


# ----------------------------------------------------------------------------
# Execução de uma repetição e de um experimento
# ----------------------------------------------------------------------------
def rodar_pso(base, cfg: PSOConfig, seed):
    """Uma busca PSO + avaliação do gbest no teste. Devolve (resumo, histórico)."""
    dados = preparar(base, seed, cfg.n_amostra)
    t0 = time.perf_counter()
    r = pso(dados, cfg, seed)
    tempo = time.perf_counter() - t0
    w, k = decodificar(r["u"])
    bt = avaliar_teste(w, k, dados)
    resumo = dict(base=base, seed=seed, metodo="pso", fitness=r["fitness"],
                  bacc_loo=1 - r["fitness"], bacc_teste=bt,
                  gap=(1 - r["fitness"]) - bt, k=k, tempo=tempo,
                  ult_melhora=r["ult_melhora"],
                  frac_u_baixo=float(np.mean(r["u"][:-1] < 1 / 3)),
                  u=";".join(f"{x:.5f}" for x in r["u"]), **asdict(cfg))
    return resumo, r["hist"]


def rodar_comparacoes(base, seed, n_amostra=1000, n_aval=500):
    """Busca aleatória e k-NN sem pesos (mesma amostra da semente) + k-NN padrão."""
    dados = preparar(base, seed, n_amostra)
    out = []
    t0 = time.perf_counter()
    ra = busca_aleatoria(dados, n_aval, seed)
    tempo = time.perf_counter() - t0
    w, k = decodificar(ra["u"])
    bt = avaliar_teste(w, k, dados)
    out.append(dict(base=base, seed=seed, metodo="aleatoria", fitness=ra["fitness"],
                    bacc_loo=1 - ra["fitness"], bacc_teste=bt, gap=(1 - ra["fitness"]) - bt,
                    k=k, tempo=tempo, frac_u_baixo=float(np.mean(ra["u"][:-1] < 1 / 3)),
                    u=";".join(f"{x:.5f}" for x in ra["u"]), n_amostra=n_amostra,
                    curva=";".join(f"{x:.6f}" for x in ra["curva"])))
    t0 = time.perf_counter()
    rs = knn_sem_pesos(dados)
    out.append(dict(base=base, seed=seed, metodo="knn_sem_pesos", fitness=rs["fitness"],
                    bacc_loo=1 - rs["fitness"], bacc_teste=rs["bacc_teste"],
                    gap=(1 - rs["fitness"]) - rs["bacc_teste"], k=rs["k"],
                    tempo=time.perf_counter() - t0, n_amostra=n_amostra))
    out.append(dict(base=base, seed=seed, metodo="knn_padrao", bacc_teste=knn_padrao(dados),
                    k=5, n_amostra=n_amostra))
    return out


def hist_para_df(hist, **chaves):
    df = pd.DataFrame(hist)
    df.insert(0, "iter", np.arange(len(df)))
    for c, v in chaves.items():
        df[c] = v
    return df
