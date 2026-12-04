# 555. Cerrar por valor esperado neto

[Protocolo sellado](PROTOCOL.md) en `2f863c2e`. EURUSD de 554, sin cambiar
predictor, entradas, ventanas ni costes. Cada fila evaluada se reconcilio
contra el archivo de 554 y se recuperaron las primeras salidas del control
congelado. 1.251 ordenes, 8.805 turnos, 2021-2023. Sin usar 2024. Todos los
importes son deltas frente a mantener esos fills a unidades fijas, no
retornos de una cuenta con reentrada o capitalizacion.

| Ano | Fit/cal/evaluacion, turnos | Control 554 USD | Estado: margen R / cierres / USD | Estado + estacional: margen R / cierres / USD |
|---|---|---:|---|---|
| 2021 | 2099/702/3159 | +335,72 | 1,090 / 32 / +188,22 | 0,788 / 88 / +423,84 |
| 2022 | 5166/773/2881 | -93,81 | 0,208 / 95 / +2098,15 | 0,291 / 156 / +634,66 |
| 2023 | 8078/763/2765 | +115,97 | 0,135 / 150 / -342,98 | 0,157 / 168 / +52,42 |
| Total | 8805 de evaluacion | +357,88 | 277 / +1943,39 | 412 / +1110,92 |

**Metodo.** Ridge estandarizado (alpha=1, solucion SVD, sin epocas/paciencia).
Etiqueta por turno: neto de salir a mercado menos neto pasivo, dividido por
riesgo nominal inicial en USD hasta el SL. El coste de ejecucion y financiacion
si entran en los dos netos. Mismos cuatro predictores causales que 554
(distancias a ambas barreras en ATR, lado y horas al corte); brazo secundario
anade los ocho deltas pronosticados. Fit desde 2020 hasta septiembre anterior,
purga por salida pasiva, margen seleccionado en octubre-diciembre anterior,
sin refit. Si no se supera estrictamente el margen, se espera. La etiqueta
compara con no intervenir nunca; no estima el valor de esperar un turno y
conservar todas las alternativas.

**Error y utilidad.** RMSE en R de la media constante por ano: 1,602 / 1,375 /
1,369; del estado: 1,701 / 1,356 / 1,371; del combinado: 1,696 / 1,378 /
1,388. La regresion de estado solo supera a la constante en 2022. Cerrar por
estimacion positiva sin margen dio -2583,20 USD con estado y -1337,32 USD
con el combinado. El margen calibrado no convierte el resultado en evidencia
estable: sin 2022 el delta del estado frente a HOLD es -154,76 USD. En 2022
sus tres mejores semanas de apertura aportan +1643,31 USD de +2098,15 USD.

**Comparacion pareada.** En las 153 semanas con aperturas, 10.000 remuestras
por semana estratificadas por ano, el estado con margen supera al control
554 por +1585,51 USD (intervalo descriptivo 95 %: -2311,54 a +5717,31).
Frente a HOLD: -1849,45 a +5906,11 USD. El combinado supera al control por
+753,04 USD (-3323,68 a +4841,91). No justifican promocion. Estos intervalos
no incluyen la incertidumbre de reentrenamiento ni de seleccion de estrategia.

**Siguiente contraste.** Congelar puntuaciones y diagnosticar la
transferencia del margen: comparar distribuciones y valor realizado por
banda de puntuacion entre el trimestre de calibracion y el ano siguiente,
con recuentos por posicion, contribucion semanal y referencia HOLD. Sin
elegir un umbral mirando el ano evaluado ni lanzar otro entrenamiento.

[Utilidad y margen](utility.csv) · [Error en R](regression.csv) ·
[Intervalos pareados](paired_weeks.csv) · [Ordenes](orders.csv.gz) ·
[Turnos puntuados](scores.csv.gz) · [Salidas](exits.csv.gz) · [Pesos](models.json).
Reproduccion: `python -m tools.role555_exit_value SRC MARKET RECIPE FOLDS`
con los insumos de 554. En el CSV de umbrales, inf significa abstencion.
