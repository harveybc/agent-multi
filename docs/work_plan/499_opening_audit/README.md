# 499. Auditoría de aperturas EURUSD, 2020–2024

**Resultado:** el selector estacional sobreestima el beneficio bruto en los
cinco años. La sobreestimación del beneficio, no la subestimación de costes,
explica casi toda la brecha entre pronóstico y realización. Los costes reales
del simulador sí bastan para convertir el pequeño bruto positivo agregado en
pérdida. El caso más desfavorable es BUY 48 h, que ya pierde antes de costes.
No cambiar las reglas, promover un horizonte ni escoger un umbral con esta tabla.

## Cuenta de referencia

Cuenta siempre disponible salvo posición abierta, mismo actor/selector,
tamaño relativo y perfil de costes que en 485/497. Cada enero inicia con
USD 10.000. Importes en USD al tamaño efectivamente negociado en cada cuenta.
El bruto es el movimiento sin fricción **en los mismos fills**: no es un
backtest alternativo que elimine el spread y vuelva a resolver barreras.
Coste = spread + comisión de ambas patas + slippage de entrada/salida − swap
acreditado. Un swap negativo es un coste. Escala 6/24/48 h parametriza las
barreras; no significa que se mantenga la posición ese número de horas.

| Año | Órdenes | Bruto | Coste neto | Neto | Retorno |
|---|---:|---:|---:|---:|---:|
| 2020 | 96 | +1.289,70 | 1.114,72 | +174,98 | +1,75 % |
| 2021 | 91 | −318,21 | 869,25 | −1.187,46 | −11,87 % |
| 2022 | 121 | −13,11 | 619,40 | −632,51 | −6,33 % |
| 2023 | 126 | +544,79 | 777,84 | −233,05 | −2,33 % |
| 2024 | 103 | −511,58 | 569,67 | −1.081,25 | −10,81 % |
| Suma de cinco cuentas | 537 | +991,60 | 3.950,88 | −2.959,29 | |

Los costes suman comisión **1.562,71**, slippage **952,75**, spread **812,68**
y financiación neta cargada **622,74** (redondeos por separado). 278/537
ganadoras. Retorno encadenando los cinco porcentajes anuales: −26,83 %.
Como control secundario, con pausa hubo 485 entradas, +4.099,01 brutos,
3.697,48 de costes y +401,53 netos **sumando las cuentas**; al encadenar
los años dio −2,34 %. No mezclar ambos conjuntos como observaciones independientes.

| Apertura | N | Ganadas | Bruto | Coste | Neto |
|---|---:|---:|---:|---:|---:|
| BUY 6 h | 55 | 28 | +292,49 | 497,37 | −204,88 |
| BUY 24 h | 50 | 26 | +250,16 | 657,90 | −407,73 |
| BUY 48 h | 113 | 53 | −2.587,76 | 1.609,48 | −4.197,24 |
| SELL 6 h | 56 | 32 | +1.292,76 | 327,27 | +965,49 |
| SELL 24 h | 56 | 30 | +174,28 | 229,04 | −54,76 |
| SELL 48 h | 207 | 109 | +1.569,66 | 629,83 | +939,83 |

En BUY 48 h se cargaron 923,65 USD de swap. El resultado neto de esta
combinación fue positivo en 2020 y negativo en los cuatro años siguientes.
No se puede sumar 4.197,24 al resultado eliminando esas compras: se liberarían
horas, cambiarían las operaciones posteriores y el tamaño de la cuenta.

## Qué sabía el selector

Para comparar pronósticos y resultados, aquí cada apertura se expresa en
USD por una **misma cuenta de 10.000**; por tanto los promedios siguientes
no son el PnL del libro dividido por 537. Bruto previsto **+85,49** frente
a **+5,96** observado. Coste previsto **7,62** frente a **8,03**. Neto
previsto **+77,87** frente a **−2,06**. De los 79,94 USD de optimismo medio,
79,53 corresponden al bruto y 0,41 al coste. Es una medición **condicional a
haber abierto** y elegido el máximo; no prueba por sí sola la causa estadística
de ese optimismo ni atribuye el error al predictor STL.

El orden tampoco es estable: al dividir las aperturas de **cada año** en
tres grupos por puntuación y reunir grupos equivalentes, los tercios bajo,
medio y alto previeron +21,90 / +68,15 / +142,99 y realizaron
−2,81 / +14,70 / −17,62 USD. Las cinco correlaciones de rango anuales
están entre −0,159 y +0,095. Los tercios son descriptivos, no un filtro.

## Dos contrafactuales

- **Dirección:** mismo instante y escala, lado contrario, mismo capital
  inicial hipotético y reglas de salida/costes. Media elegido −2,06 vs espejo
  −17,62; diferencia pareada **+15,55** (intervalo descriptivo 95 %
  **−28,56 a +59,48**). Para BUY 48 h el elegido da −36,45 y su espejo
  +12,79 USD. Eso no implica que invertir todas las señales sea rentable.
- **Hora:** comparar cada apertura con el promedio de *otras* horas de
  decisión de su mismo bloque de liquidación y franja UTC de seis horas,
  conservando lado y escala, sin exigir que el selector las aprobara. Hubo
  pares para las 537 aperturas. Diferencia **+1,48** (intervalo **−15,31
  a +18,57**). No se demuestra una ventaja de timing. No se igualó tiempo
  restante hasta cierre, volatilidad ni ocupación en las horas alternativas;
  es diagnóstico, no una cartera ni una estimación causal.
- Intervalos percentiles: 5.000 remuestreos de bloques con aperturas,
  estratificados por año, manteniendo los pares juntos; no cubren el riesgo
  de régimen futuro, la dependencia entre semanas o la selección histórica
  de la estrategia.

## Alcance y reproducción

No se usaron decisiones, predicciones, precios ni retornos de 2025. Se
emplearon los cinco modelos cronológicos de cada tarea corta/larga y sus
semestres de calibración previos al año respectivo, solo con etiquetas
económicas maduras. No se reentrenaron redes ni se buscaron parámetros.
En 2020–2023 ambos libros reproducen 485 (instante de entrada/salida, lado,
escala, saldo y PnL). En 2024 se reprodujeron selección, admisión, salida,
duración de pausa y PnL contra el motor independiente de 498, al que se
entregó un parquet físicamente truncado antes de 2025.

[Libro por operación](entries.csv.gz), [cuentas por año](annual.csv),
[año × lado × escala](annual_side_horizon.csv), [lado × escala](side_horizon.csv),
[promedios y costes](pooled.csv), [intervalos pareados](paired.csv),
[tercios](score_thirds.csv), [correlación anual](rank_by_year.csv).
Los grupos sin operaciones no aparecen en los CSV.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m tools.role499_opening_audit \
  "$MODELS477" "$MODELS497" "$HIST397" "$MARKET" "$BUNDLE" \
  docs/work_plan/485_cash_wait docs/work_plan/499_opening_audit
```

**Siguiente diagnóstico propuesto:** medir, antes de aplicar la selección,
el error previsto/realizado de las seis candidatas en los mismos orígenes;
compararlo después de elegir dirección, después de elegir escala y tras
admisión/ocupación. Distingue un error común de valoración de la amplificación
por elegir máximos ruidosos. Mantener congelados pesos, ventanas y costes;
no ajustar nada en 2025.
