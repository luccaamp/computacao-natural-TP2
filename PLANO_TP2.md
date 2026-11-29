# TP2 – PSO para ajustar um k-NN com pesos por atributo — Plano de execução

> Entrega: **30/11/2026, 23h59** (Moodle, um .zip com o notebook `.ipynb` e o relatório em PDF).
> Bibliotecas permitidas: NumPy, pandas, scikit-learn (+ matplotlib para os gráficos). O PSO, o voto e a fitness são implementados por nós.

---

## 1. O que entendi do projeto

**Pergunta central:** o k-NN ajustado pelo PSO (pesos `w` + `k`) é melhor que
(a) o k-NN padrão do sklearn, (b) um k-NN sem pesos com `k` bem escolhido e (c) uma busca aleatória com o mesmo orçamento?

**Mas o foco da nota é a análise dos parâmetros do PSO** (exploração vs. explotação): inércia, c1/c2, vmax, tamanho do enxame × iterações, e o tamanho da amostra da fitness.

### As bases (já conferi os arquivos)

| Base | p | Treino (classes) | Teste (classes) | Observação |
|---|---|---|---|---|
| aurora | 48 | 12.818 (12.091 / 727) | 5.000 (4.031 / 969) | binária, 17:1 no treino |
| boreal | 30 | 9.876 (9.249 / 627) | 4.755 (3.083 / 1.672) | binária, 15:1 no treino |
| caatinga | 120 | 2.480 (5 classes × 46, 6 classes × 375) | 1.375 (11 × 125, balanceado) | 11 classes, só 46 exemplos nas classes raras |

Sem NaN, sem cabeçalho, classe na última coluna. Todas têm atributos de ruído escondidos.

**Detalhe importante para a discussão:** na caatinga, a amostra estratificada de 1.000 tem só ~18 exemplos de cada classe rara (com 250, ~5). Isso deixa a fitness ruidosa → risco de overfitting da busca (1−f acima do teste). Já o k-NN final usa o treino inteiro como base de vizinhos (mais denso), o que pode deixar o teste *acima* de 1−f.

---

## 2. Como a professora ensinou (e como isso entra no trabalho)

Das aulas 15 (PSO), 16 (PSO-aplicações) e 17 (HPO):

| Conceito da aula | Como usar no TP |
|---|---|
| Fluxograma: inicializa → avalia → atualiza pBest/gBest → atualiza v e x → critério de parada | Estrutura exata do laço do PSO (seguir a mesma ordem e nomenclatura: pbest, gbest, ω, c1, c2, φ1/φ2 → r1/r2) |
| `v = ωv + c1φ1(p−x) + c2φ2(g−x)`; ω<1 desacelera, ω≥1 diverge | Eq. (5); justificar valores de ω na análise |
| Inércia linear decrescente 0,9→0,4; desvantagem: "não volta para o modo de exploração" | Variante ω linear; comentar a desvantagem nas curvas de diversidade |
| c1 = vetor cognitivo, c2 = vetor social; controlam exploration × exploitation | Vocabulário para a análise c1/c2 |
| Vmax por dimensão (clip) | Clip de cada coordenada em [−vmax, vmax] antes de atualizar x |
| Robôs: "se x sai da arena, vai para a borda"; vmax ≈ 1/10 do lado é bom compromisso; "tamanho do enxame mascara os parâmetros" | Tratamento de borda (clamp + zerar velocidade); vmax = 0,2 e 0,05 são da mesma ordem; usar esse argumento ao discutir 50×10 vs 10×50 |
| Topologias: estrela (gbest, converge rápido) × anel (cobre mais o espaço, converge devagar) | Parte opcional: topologia em anel |
| Seleção de atributos com PSO contínuo + limiar e 5-NN (Xue et al.): platôs, posições redundantes, custo da fitness | Paralelo direto com o nosso problema (pesos contínuos ~ seleção suave; decodificação de k gera platôs) |
| psoCNN: fitness barata (1 época) é ruidosa e enviesada; só o gBest final é avaliado completo no teste | Mesma lógica da nossa amostra de 1.000: fitness barata/ruidosa, gBest avaliado uma vez no teste |
| HPO: random search é baseline obrigatório; lida melhor com dimensões irrelevantes (baixa dimensionalidade efetiva, Bergstra & Bengio) | Busca aleatória como comparação; discutir por que, com muitos atributos de ruído, o PSO deveria ganhar dela (ou não) |

Estilo esperado (pelos slides e pelo enunciado): análise **experimental e explicativa** — sempre "o que aconteceu, por quê, e em que caso isso é ruim", com curvas, média ± desvio, comparação por semente e sem escolher configuração pelo teste.

---

## 3. Decisões de implementação (respostas às 6 perguntas do enunciado)

1. **Vizinhos de forma eficiente** – NumPy puro, vetorizado:
   `Xw = X * w`; `D² = ‖x‖² + ‖z‖² − 2·Xw·Xwᵀ`; `np.maximum(D², 0)`; `sqrt`; diagonal = `inf` no LOO; `np.argpartition(D, k, axis=1)[:, :k]`.
   Voto vetorizado: matriz de votos `(n, c)` acumulada com `np.add.at` (ou one-hot × pesos), peso = `(1/(d+ε)) · n/(c·n_i)`. `argmax` → empate vai para a classe de menor índice (igual ao sklearn).
   Otimização extra: para o k-NN sem pesos, calcular os 51 vizinhos **uma vez** (ordenados) e avaliar os 26 valores de k reaproveitando.
2. **Partículas fora de [0,1]** – *clamp* na borda (`np.clip`) e zerar a componente da velocidade naquela coordenada (parede absorvente). Justificativa: igual à "Restrição 1" dos robôs da aula; simples; mantém a decodificação válida. (Citar no relatório as alternativas: reflexão, reinicialização aleatória.)
3. **Inicialização** – posições `U[0,1]^{p+1}`; velocidades `U[−vmax, vmax]` (ou pequenas, ex. `U[−vmax, vmax]·0,1`, decidir e justificar). pbest = posição inicial.
4. **Amostra da fitness** – função `preparar(base, seed, n_amostra)`: padroniza com média/desvio do **treino inteiro** (desvio 0 → 1), sorteia a amostra estratificada com `train_test_split(..., train_size=n, stratify=y, random_state=seed)` e devolve um objeto/dict. **PSO, busca aleatória e k-NN sem pesos recebem o mesmo objeto** → mesma amostra por semente. Gerador do PSO: `np.random.default_rng(seed)` separado.
5. **Critério de parada** – orçamento fixo de avaliações (500 = partículas × iterações), para manter a comparação justa entre configurações. Registrar também "iteração da última melhora do gbest" para medir convergência precoce.
6. **Parâmetros não hardcoded** – `@dataclass PSOConfig(n_particulas, n_iter, w, w_final|None, c1, c2, vmax, topologia='global'|'anel', n_amostra, seed)`; uma função `rodar_experimento(base, config, seeds)` que devolve DataFrame + histórico. Execuções paralelas com `joblib.Parallel` (12 núcleos disponíveis).

**Fitness:** `f(u) = 1 − bacc_LOO(w, k)` na amostra (minimizar).
**Decodificação:** `w_j = 10^{−3(1−u_j)}`; `k = 2·min(⌊26·u_{p+1}⌋, 25) + 1`.
**k-NN final:** pesos e k do gbest, base de vizinhos = treino inteiro (n_i do treino inteiro), avaliado **uma única vez** no teste.

---

## 4. Estrutura do notebook

1. **Célula única de definições** (recomendação do enunciado): imports, carregamento, padronização, `decodificar`, `knn_predict` (LOO e treino→teste, voto ponderado ou comum), `bacc`, `fitness`, `PSO` (com coleta de estatísticas), `busca_aleatoria`, `knn_sem_pesos`, `preparar`, `rodar_experimento`.
2. **Sanidade:** pesos = 1, k = 5, voto comum → predições no teste idênticas às do `KNeighborsClassifier()` (assert nas 3 bases). Medir o tempo de uma fitness e de uma busca.
3. **Comparações obrigatórias** (10 sementes × 3 bases, amostra 1.000, config sugerida).
4. **Estudo dos parâmetros** (5 sementes por variante, uma variável por vez).
5. **Configuração final** (escolhida pela fitness/curvas) nas mesmas 10 sementes.
6. **Tamanho da amostra** (250 / 1.000 / 2.000).
7. **Análise dos pesos.**
8. (Opcional) **Topologia anel vs global.**
9. Salvar resultados em CSV/pickle (`resultados/`) para não precisar rodar de novo ao gerar figuras.

### Estatísticas a coletar (todas as iterações, inclusive a 0)
- fitness do gbest e média das fitness dos pbest;
- diversidade = média de ‖u_i − ū‖ no espaço [0,1]^{p+1};
- norma média da velocidade;
- fração de partículas que melhoraram o pbest.

Ao fim de cada busca: fitness do gbest, k, pesos (e o vetor u), bacc de teste, (1−f) − bacc_teste, tempo.
Busca aleatória: melhor fitness a cada 20 avaliações.

---

## 5. Experimentos (ordem do guia do enunciado)

| Passo | O quê | Sementes | Nº de buscas |
|---|---|---|---|
| 1 | Sanidade k-NN × sklearn + medir tempo | – | – |
| 2 | Comparações: kNN padrão, kNN sem pesos (26 k), busca aleatória (500 avaliações), PSO sugerido (20×25, ω=0,7, c1=c2=1,5, vmax=0,2) | 10 | ~60 buscas |
| 3a | ω ∈ {0,4; 0,7; 0,9; linear 0,9→0,4} | 5 | 3 bases × 4 |
| 3b | (c1,c2) ∈ {(1,5;1,5), (2,5;0,5), (0,5;2,5)} | 5 | 3 × 3 |
| 3c | vmax ∈ {0,05; 0,2; 1} | 5 | 3 × 3 |
| 3d | enxame × iterações ∈ {20×25, 50×10, 10×50} | 5 | 3 × 3 |
| 3e | (iterativo) re-testar o melhor de um parâmetro após ajustar outro | 5 | poucas |
| 4 | Config final escolhida **pela fitness e pelas curvas**, 10 sementes; comparar com passo 2 (diferença > desvio entre sementes? melhor nas 3 bases?) | 10 | 30 |
| 5 | Amostra 250 e 2.000 com a config final (tempo; 1−f vs teste; overfitting com 250) | 10 | 60 |
| 6 | Pesos: fração de u_j < 1/3 vs 1/3 esperado ao acaso; consistência entre sementes (heatmap atributo × semente); atributos quase sempre desligados | – | – |
| Opc. | Anel vs global | 5–10 | 30 |

Custo estimado (enunciado: 10–20 s/busca): ~400 buscas ≈ 1,5–2 h em um núcleo; com 10–12 processos em paralelo, ~10–15 min. **Rodar primeiro um teste curto para medir o tempo real.**

### Gráficos/tabelas
- Para cada parâmetro e base: 4 curvas (gbest, média pbest, diversidade, velocidade, fração de melhora) média ± faixa de desvio entre sementes, uma linha por variante.
- Curva de convergência PSO vs busca aleatória (eixo x = avaliações).
- Tabela: bacc de teste (média ± dp) dos 4 métodos por base + nº de sementes em que o PSO venceu cada um; também a comparação na fitness (PSO vs aleatória).
- Scatter 1−f × bacc teste (por configuração / tamanho de amostra), com a diagonal.
- Tabela tamanho da amostra: tempo, 1−f, teste, gap.
- Heatmap dos pesos (log10 w) atributo × semente; barra da média por atributo.

---

## 6. Perguntas que o relatório precisa responder (checklist)

- [ ] Quais parâmetros convergem cedo (diversidade cai rápido: ω baixo, social, vmax pequeno?) e quais ainda exploram no fim (ω=0,9, cognitivo, vmax=1)?
- [ ] Convergir cedo é ruim? Quando (fitness ruidosa/multimodal, muitos atributos como caatinga p=120)?
- [ ] Comportamentos diferentes → resultados finais diferentes? Igual nas 3 bases? Por quê (platô da fitness, ruído da amostra, p)?
- [ ] Melhor fitness = melhor teste?
- [ ] PSO vs kNN padrão / sem pesos / aleatória — no teste e na fitness, por semente.
- [ ] 1−f vs teste: o que deixa acima (overfitting à amostra, viés de seleção do máximo de 500 avaliações) e abaixo (k-NN final com treino inteiro, mais vizinhos; amostra pequena nas classes raras)?
- [ ] Amostra 250/1.000/2.000: tempo (≈ quadrático em n), qualidade da estimativa, overfitting com 250 e dezenas de pesos.
- [ ] Pesos: o PSO desliga mais que 1/3? Consistente entre sementes? Há atributos sempre baixos (prováveis ruídos)?
- [ ] Bacc de teste da config final (média ± dp) e tempo de uma busca, por base.

## 7. Estrutura do relatório (PDF)

1. **Introdução** – problema, k-NN ponderado, pergunta central.
2. **Implementação** – representação/decodificação, voto, fitness LOO na amostra, PSO (eqs., clip, borda, inicialização, parada), estatísticas, decisões 1–6.
3. **Experimentos** – setup (sementes, máquina, tempo); comparações obrigatórias; impacto de cada parâmetro; config final; tamanho da amostra; pesos; (topologia).
4. **Conclusões.**
5. **Bibliografia** – as 5 referências do enunciado (+ slides da disciplina).

## 8. Cronograma sugerido (2 dias)

- **Dia 28 (hoje):** célula de definições + sanidade vs sklearn + medir tempo; rodar passo 2 (comparações) em background.
- **Dia 29:** estudo de parâmetros (3a–3d) em paralelo; escolher config final; rodar passos 4–5; gerar figuras; análise dos pesos; (anel se sobrar tempo).
- **Dia 30:** escrever o relatório, revisar, zipar notebook + PDF e entregar.
