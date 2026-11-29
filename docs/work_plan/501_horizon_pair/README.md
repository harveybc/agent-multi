# 501. ¿El margen entre el primer y el segundo horizonte predice cuál gana?

**No se observa una ordenación útil para las aperturas efectivas.** EURUSD 2020–2024, actor, datos, ventanas y costes de 499/500. En cada hora y manteniendo el lado elegido, se ordenaron 6, 24 y 48 h por puntuación neta antes de comparar los dos primeros por PnL neto realizado. Los importes son USD por decisión hipotética con cuenta de 10.000. La ventaja es primero menos segundo; no es retorno de cartera.

| Universo | Pares | Gana / pierde / empata el favorito | Acierto sin empates | Ventaja prevista | Realizada [intervalo 95 %] | Spearman margen vs. ventaja realizada |
|---|---:|---:|---:|---:|---:|---:|
| Todas las horas elegibles | 17.987 | 5.158 / 5.164 / 7.665 | 49,97 % | +23,45 | +2,57 [−2,54; +7,63] | +0,009 |
| Puntuación positiva | 12.496 | 3.268 / 3.400 / 5.828 | 49,01 % | +25,63 | −1,08 [−6,23; +4,18] | +0,005 |
| Aperturas efectivas sin pausa | 537 | 175 / 214 / 148 | 44,99 % | +23,47 | −11,15 [−27,10; +3,91] | −0,030 |

Todos los empates realizados en los tres conjuntos corresponden a pares que liquidaron en la misma barra de cierre obligatorio. No hubo empates previstos entre primero y segundo (tolerancia de 1e-8 USD). Los empates se excluyen sólo de la tasa de acierto; sí cuentan en la ventaja económica. Los intervalos descriptivos remuestrean 5.000 veces semanas completas del conjunto respectivo dentro de cada año. Para las 537 aperturas, el intervalo de acierto sin empates es [40,05 %; 49,73 %]. No es una prueba prospectiva, ni son tres muestras independientes.

En esas aperturas, el favorito realiza −2,06 USD frente a +9,08 del segundo en los mismos instantes. Por tercios del margen previsto dentro de cada año, la ventaja prevista media sube de +6,11 a +20,26 y +43,69; la realizada es +0,87, −25,33 y −9,02, respectivamente. No hay mejora monótona. Ordenar por un margen aún mayor no queda justificado, ni tampoco operar automáticamente el segundo: al cambiar su horizonte cambia el instante de salida y el conjunto de aperturas posteriores.

**Verificación:** se cotejaron entrada, lado, horizonte favorito, salida y neto con el libro 499. Sólo se leyeron resultados económicos de los cortes de evaluación 2020–2024 y sus calibraciones históricas; no se ajustaron pesos ni estrategias. Los tamaños de las barreras dependen del horizonte; no se usa éste como duración fija.

[Pares por origen](origin_pairs.csv.gz), [resumen e intervalos](pooled.csv), [anual](annual.csv), [tercios del margen](terciles.csv), [lado y pareja ordenada](pairs.csv), [diagnóstico anterior](../500_selector_stages/README.md).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m tools.role501_horizon_pair \
  "$MODELS477" "$MODELS497" "$HIST397" "$MARKET" "$BUNDLE" \
  docs/work_plan/499_opening_audit docs/work_plan/501_horizon_pair
```
