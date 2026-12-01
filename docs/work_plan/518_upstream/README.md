# 518. El historial directo mejora el ranking, no el neto absoluto

En siete cortes históricos de USDJPY H6, una lectura lineal de las ventanas reales superó al encoder congelado para ordenar ventas hipotéticas de igual horario. La mejora no exige ampliar la salida a 858 dimensiones: el control temporal PCA de 208 componentes también superó al encoder de 208. Esto localiza una diferencia entre representaciones de estas entradas bajo esta cabeza y objetivo; no demuestra que el encoder sea la causa única ni que un modelo operativo gane dinero.

| Lectura | Ancho | Diferencia TRAIN (mediana) | Diferencia posterior | Mejora pareada vs encoder (IC 95 %) | Semestres positivos | Neto posterior del grupo superior |
|---|---:|---:|---:|---:|---:|---:|
| Encoder congelado de 512 | 208 | +7,77 | −2,33 | referencia | 2/7 | −6,18 |
| Última observación | 66 | +4,76 | −1,71 | +0,62 [−5,04; +5,85] | 3/7 | −4,76 |
| Ventana completa directa (primario) | 858 | +12,21 | +2,73 | +5,05 [+0,75; +9,13] | 6/7 | −3,08 |
| Ventana completa, PCA en TRAIN | 208 | +11,40 | +3,45 | +5,77 [+1,35; +9,97] | 6/7 | −2,78 |

Unidades: pb netos sobre nominal fijo. Diferencia = neto de la venta mejor puntuada menos neto de la peor por celda (mismo día y hora UTC, hasta cuatro semanas). La mejora pareada compara ambos métodos dentro de las mismas celdas; no es el IC del diferencial absoluto. Este último es [−0,37; +6,42] para el primario y [+0,22; +7,13] para PCA. No se ha demostrado superioridad del PCA sobre la ventana directa. Los intervalos son descriptivos, los controles secundarios son exploratorios.

**Condiciones.** Misma máscara causal de 66 columnas, mismo origen y ventana de 13 observaciones con stride 2, BUY/SELL ejecutables, costes y penalización 0,01 de 512. Los brazos directos no usan valores del futuro. PCA y escalas se ajustan solo en TRAIN de cada corte. Se reconciliaron los puntajes cronológicos y las métricas TRAIN y posteriores del control. Se compararon 4.766 orígenes en 1.302 celdas y 45 grupos temporales. La mediana TRAIN no agrega las filas solapadas como réplicas independientes. No hubo DEAP, promoción, uso de 2023-H2/2024 ni cambios a producción.

**Decisión.** El primario no pasa el criterio económico de aede2bc2: el grupo superior pierde dinero. Conservar la ventana directa y PCA208 como referencias fuera de muestra de la representación. No continuar ajustando umbrales, volumen ni capas de esta variante. Antes de proponer otra estrategia, el diagnóstico acotado sería descomponer el neto del grupo superior en movimiento bruto, spread/conversión y comisiones sobre los mismos orígenes, para distinguir pérdida ya en bruto de señal insuficiente para pagar la ejecución.

[Protocolo previo](PROTOCOL.md), [resumen](summary.csv), [por semestre y varianza conservada por PCA](by_head.csv), [puntuaciones por oportunidad](scores.csv.gz). Reproducción CPU: `python -m tools.role518_upstream SRC509 JOBS509 BUNDLE CACHE511 CLOSURES WORK_PLAN MODELS512 OUT`.
