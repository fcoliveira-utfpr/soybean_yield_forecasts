#!/bin/bash
# Roda as análises do Paraná na ordem, depois de gee_extracao_pr.py e brdwgd_clima_pr.py. Retomável.
cd "$(dirname "$0")/.."; P=.venv/bin/python; L=resultados/pr/logs; mkdir -p $L resultados/pr/oof
n=$(ls dados/gee_pr/*_20[0-9][0-9].csv | wc -l); [ "$n" -eq 100 ] || { echo "extração incompleta: $n de 100"; exit 1; }
$P analise/11_base_pr.py > $L/11.log 2>&1 || { echo falhou 11; exit 1; }
$P analise/12_validacao_clima.py > $L/12.log 2>&1 || echo falhou 12
export OMP_NUM_THREADS=1
$P -u analise/14_previsoes_aninhadas.py loso ambos clima veg era simples enso ambos+enso > $L/14a.log 2>&1 & a=$!
$P -u analise/14_previsoes_aninhadas.py movel ambos clima veg era simples enso ambos+enso > $L/14b.log 2>&1 & b=$!
$P -u analise/13_esquemas_modelos.py Tendencia Ridge > $L/13a.log 2>&1 & c=$!
wait $a || echo falhou 14a; wait $b || echo falhou 14b; wait $c || echo falhou 13a
echo "previsões prontas $(date +%H:%M)"
( for k in 17_clima 15_risco 16_sensibilidade; do $P -u analise/$k.py > $L/$k.log 2>&1 || echo falhou $k; done; echo "15-17 prontos $(date +%H:%M)" ) & d=$!
unset OMP_NUM_THREADS
for m in XGB LGB RF; do $P -u analise/13_esquemas_modelos.py $m > $L/13_$m.log 2>&1 || echo falhou 13 $m; done
wait $d
$P analise/13_esquemas_modelos.py > $L/13.log 2>&1 || echo falhou 13
$P analise/19_complementos.py > $L/19.log 2>&1 || echo falhou 19
$P analise/18_figuras.py > $L/18.log 2>&1 || echo falhou 18
echo "fim $(date +%H:%M)"
