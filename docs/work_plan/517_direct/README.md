# 517. Acceso a return_1 frente a utilidad económica

El acceso directo mejora la recuperación de la señal artificial dependiente de esa variable, pero no demuestra mejora del ranking de ventas reales de USDJPY H6. Cerrar esta conexión como candidata a promoción económica bajo esta receta; mantenerla como control de instrumentación.

| Objetivo de ajuste y evaluación | Encoder | Encoder + última return_1 | Cambio pareado, IC 95 % |
|---|---:|---:|---:|
| Mercado real neto | −2,33 | −2,13 | +0,20 [−0,27; +0,71] |
| Mercado neto con señal plantada de 20 pb | +24,97 | +30,92 | +5,95 [+4,07; +7,82] |

Unidad: diferencia de neto entre la oportunidad de venta mejor y peor puntuada en el mismo día/hora UTC y grupo de hasta cuatro semanas, en pb sobre nominal. No es retorno de cuenta. Se remuestrean los mismos grupos temporales para ambas arquitecturas, dentro de cada semestre. Los intervalos son descriptivos.

**Instrumentación.** A=20: la correlación incremental mediana pasa de 0,782 a 0,958; ambas cabezas tienen ranking positivo en 7/7 semestres y el límite inferior de su diferencial supera cero. Solo la conexión directa pasa también el umbral de correlación (0,80) de 516. El valor directo es la última observación disponible de la entrada seleccionada en la ventana cerrada, no la copia recortada usada para construir la etiqueta sintética. La estandarización ridge usa exclusivamente los datos de ajuste de cada corte.

**Mercado real.** En A=0 ambas arquitecturas tienen diferencial positivo en solo 2/7 semestres. Las oportunidades mejor puntuadas dan −6,18 pb en el control y −6,09 pb con la conexión directa. El acierto en la ordenación de pares pasa de 48,13 % a 48,40 %. No se detecta una ventaja reproducible; no se concluye que el efecto sea exactamente cero ni que toda la representación temporal sea adecuada o inadecuada. En la evaluación secundaria de las puntuaciones entrenadas con señal artificial contra netos reales, el diferencial tampoco es positivo (−3,71 y −1,89 pb).

**Diseño y comprobaciones.** Protocolo registrado antes de ejecutar (c0c1611e). Se mantienen idénticos los 208 valores del encoder congelado, la cabeza ridge de dos salidas, su penalización, las fechas de TRAIN y las cotizaciones. La única diferencia es una columna adicional en la cabeza. Siete cortes, 4.766 orígenes comparables, 1.302 celdas, 45 grupos temporales. Se verifican identidad y ajuste de las siete cabezas originales y las puntuaciones de control de ambos objetivos contra 516. Sin acceso a 2023-H2 o 2024, ni cambios a pesos de producción.

[Protocolo](PROTOCOL.md), [resumen](summary.csv), [cambio pareado](paired.csv), [por cabeza](by_head.csv), [linaje](lineage.csv), [puntuaciones](scores.csv.gz). Reproducción: `python -m tools.role517_direct SRC509 JOBS509 BUNDLE CACHE511 CLOSURES WORK_PLAN MODELS512 OUT`.
