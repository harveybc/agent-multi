# 544. Un óptimo lineal en TRAIN no transfiere al margen neto de 2022

[Protocolo sellado](PROTOCOL.md) en `d8086e0b`. USDJPY H6. Se conservó el
encoder 7 de 541, la ventana de 13 observaciones con stride 2, las 66 entradas,
las etiquetas y las fechas de 543. La SVD de TRAIN conservó las 208 dimensiones.
Dos cabezas afines independientes con intercepto. Sin inicialización aleatoria,
regularización, épocas, reducción de LR, restauración ni branching. A diferencia
de 543, ningún parámetro de esta cabeza se seleccionó por el monitor.

| MAE absoluto normalizado con la desviación de TRAIN, menor es mejor | TRAIN 2018–21 (5.600) | Monitor 2022 (1.404) |
|---|---:|---:|
| Margen constante: mediana por lado de TRAIN | 0,711191 | 1,376454 |
| Margen constante: media por lado de TRAIN | 0,711200 | 1,376342 |
| Campeones de inicio neutro 543 (media de pérdidas por semilla) | 0,710356 | 1,376342 |
| Ajuste lineal determinista sin penalización | **0,675073** | **2,253316** |

**Control positivo.** Ambas salidas plantadas se recuperaron en el monitor:
MAE BUY 2,11e-14 y SELL 3,01e-14, ambos inferiores al umbral 1e-5. Cuando
la solución de mínimos cuadrados tiene residuo numéricamente cero, también
minimiza el error absoluto (certificado dual cero). Con etiquetas reales el
ajustador resolvió el problema dual por programación lineal. Brecha primal-dual
media máxima 1,34e-15; residuo máximo de factibilidad dividido por n < 8e-16.
Esto verifica el óptimo empírico de TRAIN, no su unicidad ni rentabilidad.

**Márgenes reales.** El fallo no se limita a una dirección: MAE en monitor
2,286267 para BUY y 2,220365 para SELL. Diferencia pareada conjunta frente a
mediana +0,876863 (IC 95 % semanal [+0,609601; +1,159892]); frente a media
+0,876974 [+0,609658; +1,159970]; frente a inicio neutro +0,876974
[+0,609930; +1,159965]. Son 52 bloques semanales. No se simuló una cuenta.

**Decisión.** No promover ni confirmar esta cabeza en 2023. Resolver mejor el
ajuste lineal de TRAIN no arregló la transferencia y no justifica buscar más
semillas o reducir de nuevo el LR. Tampoco prueba ausencia de señal no lineal o
falta de datos como causa. Siguiente diagnóstico sin reentrenar: medir, por
dirección del embedding definida en TRAIN, si las ventanas de 2022 extrapolan
fuera del soporte de TRAIN y si allí se concentra el exceso de MAE. No elegir
un recorte de dimensiones mirando qué mejora en 2022.

[Resultados e intervalos](result.json) · [predicciones y etiquetas por fecha](predictions.csv.gz)
· [base, escalas, pesos y certificados duales](weights_and_duals.npz).
Reproducción en CPU desde la raíz:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m tools.role544_deterministic_lad
python -m pytest -q tests/test_role544_deterministic_lad.py
```
