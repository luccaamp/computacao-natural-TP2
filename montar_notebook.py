"""Monta tp2.ipynb a partir de tp2_lib.py, experimentos.py e analise.py."""
import re
import nbformat as nbf

md = lambda s: nbf.v4.new_markdown_cell(s.strip())
code = lambda s: nbf.v4.new_code_cell(s.strip())

lib = open("tp2_lib.py", encoding="utf-8").read()
exp = open("experimentos.py", encoding="utf-8").read()
exp = exp[exp.index("import json"):exp.index("def main():")]
exp = exp.replace("from tp2_lib import BASES, PSOConfig, rodar_pso, rodar_comparacoes, hist_para_df\n", "")
an = open("analise.py", encoding="utf-8").read()
an = an[an.index("R, F ="):an.index('if __name__ == "__main__":')]
an = "import matplotlib.pyplot as plt\nfrom IPython.display import Image, display\n" + an

c = []
c.append(md("""
# TP2 — Computação Natural: PSO para ajustar um k-NN com pesos por atributo

Estrutura do notebook:
1. **Definições** (célula única): dados, decodificação, k-NN vetorizado, voto, fitness LOO, PSO, busca aleatória, k-NN sem pesos.
2. **Teste de sanidade** contra o `KNeighborsClassifier()` e medição de tempo.
3. **Execução dos experimentos** (desligada por padrão: `RODAR = False` carrega os resultados salvos em `resultados/`).
4. **Análises**: comparações obrigatórias, estudo dos parâmetros, configuração final, tamanho da amostra e pesos.

As bases devem estar em `dados/<base>/<base>-{train,test}.csv` (extraídas de `tp2-bases.zip`).
"""))
c.append(md("## 1. Definições (PSO, k-NN e fitness)"))
c.append(code(lib))
c.append(md("Definições auxiliares para rodar os experimentos (variantes de cada estudo, execução paralela e retomável)."))
c.append(code("import os\n" + exp))
c.append(md("""
## 2. Teste de sanidade

Com todos os pesos iguais a 1, k = 5 e voto comum, as predições no teste têm de coincidir com as do `KNeighborsClassifier()`
(dados padronizados, treino inteiro como base de vizinhos). Medimos também o tempo de uma fitness e de uma busca completa.
"""))
c.append(code("""
from sklearn.neighbors import KNeighborsClassifier
for b in BASES:
    d = preparar(b, 0)
    yp = knn_predizer(d["Xtr"], d["ytr"], d["Xte"], np.ones(d["p"]), 5, d["c"], voto="comum")
    ys = KNeighborsClassifier().fit(d["Xtr"], d["ytr"]).predict(d["Xte"])
    assert (yp == ys).all()
    u = np.random.default_rng(0).uniform(size=d["p"] + 1)
    t0 = time.perf_counter(); [fitness(u, d) for _ in range(20)]; tf = (time.perf_counter() - t0) / 20
    print(f"{b:9s} p={d['p']:3d}  predições idênticas ao sklearn: {(yp == ys).all()}  "
          f"bacc teste (k-NN padrão) = {bacc(d['yte'], yp):.4f}  fitness: {1000*tf:.1f} ms")
"""))
c.append(code("""
# uma busca completa com a configuração sugerida (semente 0, base aurora)
r, h = rodar_pso("aurora", PSOConfig(), 0)
print({k: r[k] for k in ["fitness", "bacc_loo", "bacc_teste", "gap", "k", "tempo", "ult_melhora"]})
"""))
c.append(md("""
## 3. Execução dos experimentos

Cada busca (base, variante, semente) é independente e roda em paralelo. Todos os experimentos usam **10 sementes** (0–9).
A semente define a amostra estratificada da fitness, compartilhada por PSO, busca aleatória e k-NN sem pesos.
Com 2 núcleos, o conjunto completo levou cerca de 45 minutos. Com `RODAR = False`, os CSVs já salvos em `resultados/` são usados.
"""))
c.append(code("""
RODAR = False
ORDEM = ["comparacoes", "inercia", "coef", "vmax", "enxame", "topologia", "iterativo", "final", "amostra"]
if RODAR:
    os.makedirs(PARTES, exist_ok=True)
    for e in ORDEM:
        J = lista_jobs(e, range(10))
        falta = [j for j in J if not os.path.exists(_arquivo(*j[1:4], j[5]))]
        Parallel(n_jobs=-1)(delayed(_job)(*j) for j in falta)
        juntar(e, J)
print(open("config_final.json").read())
"""))
c.append(md("Funções de análise (tabelas e figuras a partir dos CSVs)."))
c.append(code(an + "\npd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)\n"
              "mostrar = lambda f: display(Image(filename=f'{F}/{f}'))"))
c.append(md("""
## 4. Comparações obrigatórias (configuração sugerida, amostra de 1.000)

Bacc de teste (média ± desvio entre as 10 sementes) e número de sementes em que o PSO venceu cada método,
no teste e na própria fitness (mesma amostra).
"""))
c.append(code("comparacoes()"))
c.append(code("pso_vs_aleatoria(); mostrar('pso_vs_aleatoria.png')"))
c.append(code("curvas('comparacoes', ('gbest', 'pbest_media', 'diversidade', 'velocidade', 'frac_melhora')); mostrar('curvas_comparacoes.png')"))
for e, t in [("inercia", "Inércia ω"), ("coef", "Coeficientes c1 e c2"), ("vmax", "Velocidade máxima"),
             ("enxame", "Tamanho do enxame × iterações (mesmo orçamento, eixo x em avaliações)"),
             ("topologia", "Topologia (opcional): global × anel"),
             ("iterativo", "Passo iterativo: inércia linear com vmax re-testado")]:
    c.append(md(f"## 5. Parâmetros — {t}\n\n`ult_melhora` = última iteração em que o gbest melhorou; "
                "`div_final_rel` = diversidade final / inicial."))
    c.append(code(f"display(tabela_estudo('{e}'))\ncurvas('{e}', eixo_aval={e == 'enxame'}); mostrar('curvas_{e}.png')"))
c.append(md("""
## 6. Configuração final

Escolhida pela **fitness** e pelas curvas (nunca pelo teste): inércia linear 0,9 → 0,4, demais parâmetros como na sugerida.
Rodada nas mesmas 10 sementes; os métodos de comparação não mudam.
"""))
c.append(code("""
fin = comparacoes("final"); display(fin)
s = pd.read_csv(f"{R}/comparacoes_resumo.csv"); f_ = pd.read_csv(f"{R}/final_resumo.csv")
for b in BASES:
    a, z = s[s.base == b].set_index("seed"), f_[f_.base == b].set_index("seed")
    print(f"{b:9s} teste final - sugerida = {(z.bacc_teste - a.bacc_teste).mean():+.3f} "
          f"(dp entre sementes da final {z.bacc_teste.std():.3f}); final melhor no teste em "
          f"{int((z.bacc_teste > a.bacc_teste).sum())}/10, na fitness em {int((z.fitness < a.fitness).sum())}/10")
"""))
c.append(md("## 7. Tamanho da amostra da fitness (250 / 1.000 / 2.000) com a configuração final"))
c.append(code("""
display(tabela_estudo("amostra"))
r = pd.read_csv(f"{R}/amostra_resumo.csv")
display(r.pivot_table(index="base", columns="variante", values="tempo", aggfunc="mean").round(1))
scatter_gap(["amostra"]); mostrar("gap_amostra.png")
"""))
c.append(md("""
## 8. Pesos encontrados (configuração final)

Pela decodificação, w < 0,01 sempre que u < 1/3, então um ponto aleatório já tem ~1/3 dos pesos abaixo de 0,01.
A informação mútua de cada atributo com a classe (no treino) é usada **só a posteriori**, como diagnóstico.
"""))
c.append(code("""
display(pesos("final")); mostrar("pesos_final.png")
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import spearmanr
r = pd.read_csv(f"{R}/final_resumo.csv")
for b in BASES:
    X, y, *_ = carregar_base(b)
    mi = mutual_info_classif(X, y, random_state=0)
    U = np.array([list(map(float, u.split(";")))[:-1] for u in r[r.base == b].u])
    q = np.argsort(mi); lo, hi = q[:len(q)//3], q[-(len(q)//3):]
    print(f"{b:9s} Spearman(u médio, MI) = {spearmanr(U.mean(0), mi).correlation:.2f} | u médio: "
          f"terço menos informativo {U[:, lo].mean():.2f}, terço mais informativo {U[:, hi].mean():.2f} | "
          f"atributos com MI < 0,005: {(mi < 0.005).sum()} de {len(mi)}")
"""))
nb = nbf.v4.new_notebook(cells=c, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "tp2.ipynb")
print("ok", len(c), "células")
