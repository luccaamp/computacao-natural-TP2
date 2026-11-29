#!/bin/bash
# Roda (ou retoma) os estudos em ordem, por no máximo ~LIMITE segundos no total.
LIMITE=${1:-150}; INI=$(date +%s)
for e in comparacoes inercia coef vmax enxame topologia iterativo final amostra; do
  [ -f resultados/${e}_resumo.csv ] && continue
  R=$(( LIMITE - ($(date +%s) - INI) )); [ $R -le 15 ] && break
  python3 experimentos.py $e 2 10 $R 2>&1 | grep -v Warning | tee -a logs/estudo.log
done
