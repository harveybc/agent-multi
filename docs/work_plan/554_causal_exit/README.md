# 554. Anticipar un SL no basta para justificar cerrar ahora

[Protocolo anterior al ajuste](PROTOCOL.md), `21329526`. EURUSD con los
fills y unidades de 550/551. De 1.251 aperturas evaluadas en 2021-2023,
1.025 ofrecieron un turno con pronóstico. Las otras 226 cuentan con delta
cero para ambos brazos. 8.805 turnos evaluados. Se mantuvieron las entradas
fijas, sin reutilizar la ranura; no son retornos de tres cuentas operables.

| Evaluación | Fit / selección umbral / evaluación (turnos) | Brier constante / estado / estado+estacional | AUC estado / combinado | Estado: umbral, cierres, USD vs HOLD | Combinado: umbral, cierres, USD vs HOLD | Original vs HOLD USD |
|---|---|---|---|---|---|---:|
| 2021 | 2099 / 702 / 3159 | .272 / .259 / .264 | .683 / .677 | .90, 77, +335,72 | .90, 91, +53,28 | -232,11 |
| 2022 | 5166 / 773 / 2881 | .251 / .211 / .215 | .727 / .717 | .90, 17, -93,81 | .80, 110, -779,18 | -359,66 |
| 2023 | 8078 / 763 / 2765 | .251 / .214 / .221 | .718 / .702 | .90, 10, +115,97 | abstenerse, 0, 0 | +32,66 |

**Método.** Regresión logística regularizada con intercepto. Estado:
distancias a SL y TP desde el precio ejecutable al comienzo de la barra
(bid BUY, ask SELL), divididas por el ATR de 24 barras cerradas, lado,
horas al corte. El combinado añade los ocho pronósticos archivados con
signo según el lado y en ATR. Ninguna etiqueta, máximo/mínimo actual,
saldo futuro ni información posterior en la matriz de entrada. Cada
modelo y escalador se ajusta desde 2020 hasta septiembre del año anterior;
la elección de umbral ve sólo el trimestre siguiente y luego queda fija.
No es un nuevo entrenamiento de cuatro años de los predictores; los informes
usan los ocho modelos congelados de 477. Los dos brazos se evalúan hasta
el desenlace pasivo, incluso si el controlador antiguo salió antes. Hasta
la salida original se reconciliaron turnos, disparos y delta con 551/552.

**Calibración y decisión.** El estado consigue menor Brier y mayor AUC que
el combinado en cada año, aunque su ECE en 2021 es 0,181 y su log loss
(0,751) es peor que la frecuencia histórica (0,738): no tomar el 0,90 por
una garantía del 90 %. El umbral fijo 0,50 perdió frente a HOLD en los tres
años en ambos brazos. Con el umbral seleccionado, en 2022 las 15 salidas
útiles del estado suman +531,38 USD, dos malas suman -625,20 USD. El
desenlace calendario cuenta como no-SL; no se descartó retrospectivamente.

**Incertidumbre.** La suma pareada del estado es +357,88 USD vs HOLD
(+0,29 USD por apertura); del combinado -725,89 USD. Como comprobación
descriptiva adicional, bootstrap pareado sobre 153 semanas de apertura
con operaciones, dentro de cada año, semilla 554, 10.000 remuestras:
intervalo percentil 95 % del estado vs HOLD [-1.440,54; +2.081,95] USD;
estado vs combinado [-1.527,18; +3.760,31] USD. No demuestra ventaja
económica, ni representa incertidumbre por reentrenar los modelos, elegir
la estrategia o dependencia entre semanas. Los años ya son de investigación.

**Decisión:** conservar el estado como control de clasificación, no promover
ningún cerrador. Para el siguiente contraste mantener idénticos fills, relojes,
costes y bloques; estimar directamente el delta neto de cerrar ahora frente a
mantener (objetivo por unidad de riesgo, evaluación final en USD). Comparar
contra esta política congelada y HOLD antes de probar arquitecturas más complejas.

[Probabilidad](scores.csv) · [Calibración por intervalo](calibration.csv) ·
[Utilidad y umbrales](utility.csv) · [Diferencias por semana](paired_weeks.csv) ·
[Pesos y escaladores](models.json) · [Probabilidades por turno](probabilities.csv.gz) ·
[Primer cierre por posición](exits.csv.gz). Reproducir con
`python -m tools.role554_causal_exit SRC MARKET RECIPE FOLDS` como en 551.
