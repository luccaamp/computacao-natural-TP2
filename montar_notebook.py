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
an = "import matplotlib.pyplot as plt\nfrom scipy.stats import wilcoxon\nfrom IPython.display import Image, display\n" + an

LEITURA = {
 "inercia": "**Leitura.** ω = 0,4 converge cedo (diversidade final 3–5% da inicial, velocidade caindo quase monotonicamente); ω = 0,9 ainda explora no fim (diversidade ~1/3 da inicial, velocidade alta, poucas partículas melhorando o pbest). A inércia linear 0,9→0,4 explora no começo e refina no fim, deu a melhor fitness nas três bases e, em aurora e caatinga, mantém a maior fração de partículas melhorando o pbest nas últimas iterações (0,38 e 0,47 nas iterações 20–24). Convergir cedo custa mais nas bases com mais dimensões (caatinga, p = 120: ω = 0,4 fica 0,025 pior na fitness); em boreal (p = 30) quase não faz diferença.",
 "coef": "**Leitura.** A configuração cognitiva mantém o enxame espalhado (buscas quase independentes); a social converge no mesmo ritmo da balanceada e teve a pior fitness nas três bases. As diferenças finais (≤ 0,012) ficam dentro da variação entre sementes: é o parâmetro de menor efeito.",
 "vmax": "**Leitura.** vmax = 0,05 limita tanto o passo que o enxame não atravessa o espaço em 24 iterações (pior variante nas três bases). vmax = 1 mantém a diversidade alta até o fim: ajuda em aurora, é neutro em boreal e atrapalha em caatinga (121 dimensões, passos grandes impedem o refinamento). vmax = 0,2 é o mais robusto.",
 "enxame": "**Leitura.** Com o mesmo orçamento, 50×10 ainda explora quando as avaliações acabam (diversidade e velocidade altas); 10×50 converge cedo e fica dependente da inicialização (pior em aurora, com o maior desvio no teste; melhor fitness em caatinga). 20×25 é o mais estável.",
 "topologia": "**Leitura.** No anel, a informação se espalha devagar: a diversidade final fica em ~70% da inicial e o enxame não chega a explotar em 25 iterações. Fitness pior nas três bases; no teste empata em aurora e boreal e perde em caatinga.",
 "iterativo": "**Leitura.** Com a inércia linear fixa, vmax = 0,5 empata com 0,2 em aurora e boreal (diferença menor que o desvio) e perde em caatinga; vmax = 1 piora nas três. A escolha formal está na Seção 6.",
}

c = []
c.append(md("""
# TP2 — Computação Natural: PSO para ajustar um k-NN com pesos por atributo

**Aluno:** Lucca Alvarenga de Magalhães Pinto — Matrícula 2021036736  
DCC/UFMG — Prof. Gisele L. Pappa — novembro de 2026

Estrutura do notebook:
1. **Definições** (célula única): dados, decodificação, k-NN vetorizado, voto, fitness LOO, PSO, busca aleatória, k-NN sem pesos.
2. **Teste de sanidade** contra o `KNeighborsClassifier()` e medição de tempo.
3. **Execução dos experimentos** (desligada por padrão: `RODAR = False` carrega os resultados salvos em `resultados/`).
4. **Análises**: comparações obrigatórias, estudo dos parâmetros, configuração final, tamanho da amostra e pesos.

As bases devem estar em `dados/<base>/<base>-{train,test}.csv` (extraídas de `tp2-bases.zip`). O notebook já vem executado, com todas as saídas. Se a pasta `resultados/` não existir, a Seção 3 roda todas as buscas a partir das bases (cerca de 45 min com 2 núcleos; menos com mais núcleos) e grava os CSVs usados nas análises.

**Decisões de implementação (resumo; detalhes no relatório):** vizinhos por matriz de distâncias vetorizada (`‖x‖²+‖z‖²−2x·z`, diagonal = ∞ no LOO, `argpartition`); partícula que sai de [0,1] volta para a borda e tem a componente da velocidade zerada; posições iniciais uniformes e velocidades iniciais U[−0,1; 0,1] limitadas a vmax; amostra estratificada sorteada com `random_state=semente` e compartilhada por todos os métodos da mesma semente; parada por orçamento fixo de 500 avaliações; parâmetros reunidos em `PSOConfig`. A fração de partículas que melhoraram o pbest não é definida na iteração 0 (o pbest é a própria posição inicial) e fica como NaN.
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
Com 2 núcleos, o conjunto completo levou cerca de 45 minutos. Com `RODAR = False`, os CSVs já salvos em `resultados/` são usados e só as buscas que faltarem são executadas (se a pasta `resultados/` não existir, tudo é rodado). As bases são localizadas automaticamente (`dados/`, pasta atual, subpastas ou `tp2-bases.zip`).
"""))
c.append(code("""
RODAR = False   # False: usa os resultados salvos em resultados/ e roda SÓ as buscas que faltarem; True: refaz todas
ORDEM = ["comparacoes", "inercia", "coef", "vmax", "enxame", "topologia", "iterativo", "final", "amostra"]

def garantir(e, refazer=False):
    if os.path.exists(f"resultados/{e}_resumo.csv") and not refazer:
        return
    if e == "final":                        # a configuração final é escolhida pela fitness dos estudos
        escolher_config_final()
    os.makedirs(PARTES, exist_ok=True)
    J = lista_jobs(e, range(10))
    falta = [j for j in J if refazer or not os.path.exists(_arquivo(*j[1:4], j[5]))]
    print(f"[{e}] rodando {len(falta)} buscas...")
    Parallel(n_jobs=-1)(delayed(_job)(*j) for j in falta)
    juntar(e, J)

for e in ORDEM:
    garantir(e, RODAR)
print("Resultados disponíveis:", sorted(f for f in os.listdir("resultados") if f.endswith("_resumo.csv")))
"""))
c.append(md("""
**Reprodutibilidade.** Cada busca é determinística dada a semente (amostra, PSO e busca aleatória usam geradores derivados dela).
A célula abaixo refaz duas buscas e confere que os números são idênticos aos salvos em `resultados/`.
"""))
c.append(code("""
ref = pd.read_csv("resultados/comparacoes_resumo.csv").set_index(["base", "seed"])
r, _ = rodar_pso("aurora", PSOConfig(), 0)
assert abs(r["fitness"] - ref.loc[("aurora", 0), "fitness"]) < 1e-12 and abs(r["bacc_teste"] - ref.loc[("aurora", 0), "bacc_teste"]) < 1e-12
reff = pd.read_csv("resultados/final_resumo.csv").set_index(["base", "seed"])
cf = PSOConfig(**{**asdict(PSOConfig()), **__import__("json").load(open("config_final.json"))})
r2, _ = rodar_pso("caatinga", cf, 3)
assert abs(r2["fitness"] - reff.loc[("caatinga", 3), "fitness"]) < 1e-12 and abs(r2["bacc_teste"] - reff.loc[("caatinga", 3), "bacc_teste"]) < 1e-12
print("Buscas refeitas idênticas às salvas: OK")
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
c.append(md("""
`p_*` = p-valor do teste de Wilcoxon pareado por semente (bilateral; com 10 pares, o menor p possível é 0,002).

**Leitura.** O PSO vence o k-NN padrão e o k-NN sem pesos em todas as bases (p = 0,002–0,004 no teste). Contra a busca aleatória,
vence com folga na própria fitness (10/10 ou 9/10 sementes, p ≤ 0,004), mas no teste a vantagem só é clara em caatinga (10/10);
em aurora e boreal (8/10 e 7/10) ela não é significativa (p = 0,16). Parte do ganho sobre o k-NN padrão vem do voto com correção
de classe (o k-NN sem pesos já sobe 0,13–0,15); os pesos acrescentam de 0,05 (boreal) a 0,18 (caatinga, a base com mais atributos).
"""))
c.append(code("pso_vs_aleatoria(); mostrar('pso_vs_aleatoria.png')"))
c.append(md("A busca aleatória praticamente estaciona depois de 100–150 avaliações; o PSO continua melhorando até perto do fim do orçamento (com a configuração sugerida, a última melhora do gbest ocorre em média na iteração 21 de 24)."))
c.append(code("curvas('comparacoes', ('gbest', 'pbest_media', 'diversidade', 'velocidade', 'frac_melhora')); mostrar('curvas_comparacoes.png')"))
for e, t in [("inercia", "Inércia ω"), ("coef", "Coeficientes c1 e c2"), ("vmax", "Velocidade máxima"),
             ("enxame", "Tamanho do enxame × iterações (mesmo orçamento, eixo x em avaliações)"),
             ("topologia", "Topologia (opcional): global × anel"),
             ("iterativo", "Passo iterativo: inércia linear com vmax re-testado")]:
    c.append(md(f"## 5. Parâmetros — {t}\n\n`ult_melhora` = última iteração em que o gbest melhorou; "
                "`div_final_rel` = diversidade final / inicial."))
    c.append(code(f"display(tabela_estudo('{e}'))\ncurvas('{e}', eixo_aval={e == 'enxame'}); mostrar('curvas_{e}.png')"))
    c.append(md(LEITURA[e]))
c.append(md("""
## 6. Configuração final

A escolha é feita por uma função (`escolher_config_final`): entre as **13 configurações distintas** estudadas (cada uma contada uma vez,
mesmo quando aparece em vários estudos), vence a de **menor fitness média nas três bases** — o teste nunca é usado na escolha.
A tabela mostra também a bacc de teste média de cada configuração, só para verificar a pergunta "melhor fitness = melhor teste?".
"""))
c.append(code("""
tab, _ = configs_estudadas()
display(tab.round(4))
cf = escolher_config_final()
print("Configuração escolhida:", cf)
from scipy.stats import spearmanr
for b in BASES:
    print(f"{b:9s} Spearman(−fitness, teste) entre as {len(tab)} configurações distintas = "
          f"{spearmanr(-tab[('fitness', b)], tab[('bacc_teste', b)]).correlation:.2f}")
"""))
c.append(md("Resultado da configuração final nas mesmas 10 sementes (os métodos de comparação não mudam):"))
c.append(code("""
display(comparacoes("final"))
display(final_vs_sugerida())
"""))
c.append(md("""
**Leitura.** A configuração final vence o k-NN padrão e o k-NN sem pesos em 10/10 sementes nas três bases e a busca aleatória em 8, 7 e 10 de 10
(p = 0,02; 0,23; 0,002). Em relação à sugerida, melhora a fitness de forma consistente (9, 7 e 7 de 10 sementes), mas no teste a diferença
(+0,024; −0,007; +0,003) é menor que o desvio entre sementes e não é significativa (p ≥ 0,1): **a diferença não é maior que a variação entre
sementes, e a configuração escolhida não é a melhor nas três bases** (em boreal ela empata com a sugerida).

**Acurácia balanceada de teste da configuração final (média ± dp, 10 sementes) e tempo de uma busca:** aurora 0,847 ± 0,051 (6,4 s);
boreal 0,748 ± 0,031 (6,2 s); caatinga 0,907 ± 0,022 (6,5 s).
"""))
c.append(md("## 7. Tamanho da amostra da fitness (250 / 1.000 / 2.000) com a configuração final"))
c.append(code("""
display(tabela_estudo("amostra"))
r = pd.read_csv(f"{R}/amostra_resumo.csv")
display(r.pivot_table(index="base", columns="variante", values="tempo", aggfunc="mean").round(1))
scatter_gap(["amostra"]); mostrar("gap_amostra.png")
"""))
c.append(md("""
**Leitura.** O tempo cresce ~ n² (o LOO calcula n² distâncias): 0,4 s → 6 s → 25 s. Com 250 exemplos e dezenas de pesos, o PSO sobreajusta a
amostra (em aurora há só ~14 exemplos da classe rara): 1 − f fica bem acima do teste (gap ≈ +0,15 em aurora e boreal) e o teste cai.
Com 2.000 a estimativa fica mais fiel e o teste melhora nas três bases, a um custo 4× maior. O gap positivo (estimativa acima do teste)
vem do sobreajuste à amostra e do viés de seleção (o gbest é o máximo de 500 estimativas ruidosas); o negativo (aurora e caatinga) vem do
k-NN final usar o treino inteiro como base de vizinhos, muito mais denso que a amostra.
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
c.append(md("""
**Leitura.** O PSO **não** desliga mais atributos que o acaso (fração de u < 1/3 de 0,23–0,27, abaixo de 1/3): como só os pesos relativos importam,
ele ganha mais subindo os atributos úteis do que levando os ruídos ao piso. Os pesos variam muito entre sementes (correlação média 0,05–0,11,
platôs da fitness), nenhum atributo fica quase sempre abaixo de 0,01, mas alguns ficam quase sempre altos, e o u médio correlaciona com a
informação mútua do atributo (Spearman 0,36–0,54).
"""))
nb = nbf.v4.new_notebook(cells=c, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbf.write(nb, "tp2.ipynb")
print("ok", len(c), "células")
