# ESTADO do trabalho — CN TP2 (atualizado em 28/11/2026, ~22h)

> Este arquivo existe para que outro Claude (ou pessoa), sem acesso à conversa anterior, consiga continuar o trabalho.
> Pasta: `C:\Projetos_Final_2026_02\CN - TP2`

## Objetivo e prazo

Trabalho Prático 2 de **Computação Natural (UFMG, Prof. Gisele L. Pappa)**: implementar um **PSO** (Particle Swarm Optimization) que ajusta um **k-NN com pesos por atributo**. Cada partícula tem p pesos e o valor de k. O trabalho analisa o impacto dos parâmetros do PSO e compara o resultado com o k-NN padrão, com o k-NN sem pesos (melhor k) e com uma busca aleatória.

- **Prazo: 30/11/2026, 23h59**, pelo Moodle.
- **Entrega:** um único `.zip` com o **notebook `.ipynb`** (implementação + experimentos) e o **relatório em PDF** (Introdução, Implementação, Experimentos, Conclusões, Bibliografia).
- **Restrição:** o PSO, o voto e a fitness têm de ser implementados à mão. Bibliotecas de PSO ou de HPO são proibidas. NumPy, pandas e scikit-learn são permitidos (+ matplotlib).

## O que é cada arquivo

| Arquivo | O que é |
|---|---|
| `tp2_enunciado.pdf` | Enunciado oficial (7 páginas). **Fonte da verdade**: fórmulas de decodificação, voto, fitness, parâmetros sugeridos e experimentos obrigatórios. |
| `tp2-bases.zip` | Bases de dados (aurora, boreal, caatinga; `-train.csv` e `-test.csv`, sem cabeçalho, classe na última coluna). **Fora do Git** (está no `.gitignore`), mas presente na pasta. Ainda **não foi extraído** na pasta. |
| `Slides Aulas/` | Slides da professora (aulas 13–20). Os relevantes são **15-PSO**, **16-PSO-aplicacoes** e **17-HPO**. |
| `PLANO_TP2.md` | **Plano detalhado de execução**: decisões de implementação, estrutura do notebook, tabela de experimentos, gráficos, checklist das perguntas do relatório, estrutura do relatório e cronograma. **Ler este arquivo antes de começar.** |
| `ESTADO.md` | Este arquivo. |
| `.gitignore` | Exclui venv, caches, checkpoints, CSVs/zip de dados, pickles e logs. Permite versionar `resultados/*.csv`. |

## O que já foi feito (sessão remota, 28/11 à noite)

**Ambiente real dos comandos:** o Claude remoto roda comandos numa VM Linux dentro do PC (2 núcleos, 3 GB, Python 3.10; pacotes instalados via pip). Cada comando dura no máx. 180 s e processos em segundo plano morrem ao fim do comando → por isso `experimentos.py` é **retomável** (cada busca salva `resultados/partes/*.pkl`; `bash rodar_estudos.sh 130` continua de onde parou). Commits usam GIT_AUTHOR_NAME=luccaamp. Arquivos gravados com `device_commit_files` às vezes demoram a aparecer na VM: preferir editar direto pela VM.

1. `dados/` extraído. `tp2_lib.py` = célula única de definições (k-NN vetorizado, voto, fitness LOO, PSO com estatísticas, busca aleatória, k-NN sem pesos). **Sanidade OK**: com pesos 1, k=5 e voto comum, predições idênticas ao `KNeighborsClassifier()` nas 3 bases. Uma busca ≈ 6 s (n=1000), 0,4 s (n=250), 25 s (n=2000).
2. Decisões: borda = clamp + zera a componente da velocidade; v0 ~ U[-0,1; 0,1] (limitada a vmax); parada = orçamento fixo; amostra estratificada com `random_state=seed` (mesma para todos os métodos); geradores `default_rng([seed,1])` (PSO) e `[seed,2]` (aleatória); eps = 1e-10; inércia linear aplicada nas iterações 1..T-1.
3. Experimentos completos, **10 sementes** em tudo (resultados em `resultados/*.csv`, figuras em `figuras/`, tabelas `resultados/tabela_*.csv`, gerados por `python3 analise.py`):
   - comparações obrigatórias: PSO vence k-NN padrão (10/10), sem pesos (9-10/10), aleatória (8, 7, 10 /10 no teste; 9-10/10 na fitness);
   - estudos: inercia, coef, vmax, enxame, topologia (anel) e **iterativo** (inércia linear + vmax 0,2/0,5/1);
   - **configuração final** (`config_final.json`): sugerida com inércia linear 0,9→0,4 (melhor fitness média nas 3 bases). Bacc teste: aurora 0,847±0,051; boreal 0,748±0,031; caatinga 0,907±0,022; ~6 s/busca;
   - amostra 250/1000/2000 com a final: 250 dá overfitting forte (gap +0,15 em aurora/boreal), 2000 melhora teste e custa ~4×.
   - pesos: fração u<1/3 ≈ 0,23-0,27 (NÃO desliga mais que o acaso); correlação entre sementes baixa (0,05-0,1); mas u médio correlaciona com a informação mútua do atributo (Spearman 0,36-0,54): o PSO **sobe** os úteis em vez de desligar os ruídos.

## Em andamento / próximos passos

- `tp2.ipynb` **pronto e executado** (gerado por `montar_notebook.py` a partir de `tp2_lib.py`, `experimentos.py` e `analise.py`; `RODAR=False` carrega os CSVs). Para regerar: `python3 montar_notebook.py && python3 -m nbconvert --to notebook --execute --inplace tp2.ipynb`.
- Relatório **pronto**: `relatorio/relatorio_tp2.tex` → `relatorio_tp2.pdf` (11 páginas; compilar 2× com `pdflatex` dentro de `relatorio/`; sem babel, que não está instalado na VM).
- Pacote de entrega: `entrega/TP2_CN.zip` (tp2.ipynb + relatorio_tp2.pdf), fora do git.
- **PENDENTE:** nomes na capa (hoje o relatório diz `[NOME(S) AQUI]`, linha `\author` do .tex) → recompilar e refazer o zip. Depois, revisão do usuário e entrega no Moodle (prazo 30/11 23h59).
- `relatorio_tp3.pdf` é um relatório de outra disciplina (do usuário), usado só como referência de estilo; não mexer.

## Ambiente

- Windows 11, Python 3.13.3 (`python`), numpy 2.4.4, scikit-learn 1.8.0, pandas 3.0.2. Não há venv; os pacotes estão no Python do usuário.
- 12 núcleos: dá para paralelizar sementes e bases com `joblib`.
- Atenção: `python -I` não enxerga os pacotes do usuário. Ao imprimir texto com acentos no Git Bash, use `PYTHONIOENCODING=utf-8`.

## Problemas encontrados

- Nenhum problema no projeto. Só os detalhes de ambiente acima.
- **Não há remote do GitHub** configurado; o repositório Git é só local.

Regras combinadas com o usuário: nunca apagar arquivos, nunca usar `git reset --hard` nem reescrever o histórico.

## GitHub (28/11, ~21h15)

- Repositório **público**: https://github.com/luccaamp/computacao-natural-TP2 — branch `main` = commit `6cd100c`, que é o branch local `publico` (sem slides nem enunciado) refeito com o e-mail `128113181+luccaamp@users.noreply.github.com`, porque a conta bloqueia push com o e-mail privado.
- O `master` local continua com o histórico completo (inclui os slides) e **não deve ser enviado** ao repositório público.
- Push feito pela sessão do Claude (app do Claude no GitHub instalado). Novos commits que forem para o GitHub devem usar o e-mail noreply acima.

## Auditoria final (30/11, ~22h)

- Nenhum bug encontrado no código (resultados determinísticos por semente; o notebook refaz 2 buscas e confere igualdade com os CSVs).
- Acrescentado: teste de Wilcoxon pareado (`comparacoes()`, `final_vs_sugerida()` em `analise.py`), média dos pbest nas curvas de todos os estudos, leituras em markdown em cada seção do notebook, nome e matrícula na capa, metodologia estatística e correções de texto no relatório (PSO × aleatória no teste não é significativo em boreal).
- Entrega final: `entrega/TP2_CN.zip` = tp2.ipynb + relatorio_tp2.pdf + config_final.json + resultados/*.csv (testado: extraído em pasta limpa só com `dados/`, executa sem erro).

## Revisão após críticas de outra IA (30/11, ~22h30)

- Notebook portável: `achar_arquivo` localiza as bases (dados/, pasta atual, subpastas ou extrai `tp2-bases.zip`); `garantir()` roda só as buscas que faltam. Testado em pasta limpa só com o zip da entrega + tp2-bases.zip.
- Configuração final escolhida por função (`escolher_config_final`: menor fitness média nas 3 bases entre as 13 configurações distintas) → mesma escolha (inércia 0,9→0,4).
- Spearman fitness×teste sem duplicatas: 0,75 / 0,39 / 0,83.
- Relatório: metodologia experimental, pseudocódigo, p-valores na Tabela 1, figuras de c1/c2 e topologia, números corrigidos (últ. melhora, velocidade vmax=1, fração de melhora), limitação da escolha da configuração final.
- Tempo por busca mantido como medido aqui (5,8–6,6 s na VM de 2 núcleos).
