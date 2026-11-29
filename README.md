# PSO para ajustar um k-NN com pesos por atributo

Trabalho Prático 2 de **Computação Natural** (DCC/UFMG, 2026/2). Um PSO (*Particle Swarm Optimization*) implementado do zero procura, para cada base, os pesos de cada atributo e o valor de *k* de um k-NN, maximizando a acurácia balanceada *leave-one-out* numa amostra do treino. O trabalho analisa o impacto dos parâmetros do PSO (inércia, c1/c2, vmax, enxame × iterações, topologia) e compara o resultado com o k-NN padrão do scikit-learn, com um k-NN sem pesos (melhor k) e com uma busca aleatória com o mesmo orçamento.

## Resultados (configuração final, 10 sementes)

| Base | p | Bacc de teste do PSO | k-NN padrão | k-NN sem pesos | Busca aleatória |
|---|---|---|---|---|---|
| aurora | 48 | **0,847 ± 0,051** | 0,553 | 0,706 ± 0,010 | 0,762 ± 0,045 |
| boreal | 30 | **0,748 ± 0,031** | 0,574 | 0,707 ± 0,013 | 0,731 ± 0,019 |
| caatinga | 120 | **0,907 ± 0,022** | 0,622 | 0,725 ± 0,013 | 0,783 ± 0,029 |

Uma busca (20 partículas × 25 iterações, amostra de 1.000) leva cerca de 6 s num núcleo. A análise completa está em [`relatorio/relatorio_tp2.pdf`](relatorio/relatorio_tp2.pdf).

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `tp2.ipynb` | Notebook com a implementação, o teste de sanidade, os experimentos e as análises (já executado) |
| `tp2_lib.py` | Definições: dados, decodificação, k-NN vetorizado, voto, fitness, PSO, busca aleatória |
| `experimentos.py` | Execução paralela e retomável de todos os experimentos |
| `analise.py` | Tabelas e figuras a partir de `resultados/*.csv` |
| `resultados/`, `figuras/` | Resultados por busca e histórico por iteração (CSV) e gráficos |
| `relatorio/` | Relatório (LaTeX e PDF) |

## Como rodar

Requisitos: Python 3.10+, NumPy, pandas, scikit-learn, matplotlib e joblib. As bases de dados (aurora, boreal, caatinga) foram distribuídas na disciplina e **não estão no repositório**: coloque-as em `dados/<base>/<base>-{train,test}.csv`.

```bash
python experimentos.py comparacoes      # ou inercia, coef, vmax, enxame, topologia, iterativo, final, amostra
python analise.py                        # tabelas e figuras
```

O PSO, o voto e a fitness foram implementados à mão (sem bibliotecas de PSO ou de ajuste de hiperparâmetros), como exigido pelo enunciado.
