# 610. Etiquetas de apertura en todas las horas de TRAIN

EURUSD H1, 2020–2023, costes incluidos. 24.025 horas de decisión × 3
acciones iniciales = 72.075 continuaciones hasta el cierre semanal o fin
de TRAIN. Todas parten de una cuenta plana de 10.000 USD y siguen al actor 7
desde la decisión siguiente. **19.197 horas admiten ambas aperturas**;
en 4.828 no se ejecutó ninguna y no hay etiqueta de ventaja para ellas.
No hubo horas con un solo lado ejecutable.

| Año | Horas | Ejecutables | BUY mejor | SELL mejor | Esperar mejor | Empate |
|---|---:|---:|---:|---:|---:|---:|
| 2020 | 5.938 | 4.733 | 2.198 | 2.128 | 284 | 123 |
| 2021 | 6.222 | 4.974 | 2.106 | 2.233 | 434 | 201 |
| 2022 | 5.950 | 4.774 | 2.034 | 2.208 | 271 | 261 |
| 2023 | 5.915 | 4.716 | 2.195 | 1.990 | 263 | 268 |
| Total | 24.025 | 19.197 | 8.533 | 8.559 | 1.252 | 853 |

**Qué se recuperó.** En las 19.197 horas ejecutables, la cuenta secuencial
del actor 7 estaba ocupada en 4.489, estaba plana y esperó en 13.594 y
abrió en 1.114. Se reprodujo el saldo y el recuento de las 1.114 órdenes
originales. Son 19.197 comparaciones de acción, no 19.197 trayectorias de
mercado independientes (204 semanas observadas en total).

**Señal y costes.** La ventaja media incondicional de BUY frente a esperar
fue −4,27 USD por hora ejecutable; la de SELL, −4,82. La ventaja del mejor
resultado en retrospectiva sobre el segundo tuvo mediana 34,40 USD; en
1.666 horas no superó 1 USD. Empate significa diferencia menor que medio
centavo. De los 18.344 ganadores únicos, 189 cambiaron o pasaron a empate
al estresar los costes agregados en ±25 %, con los mismos libros. Es
sensibilidad contable, no incertidumbre calibrada de broker ni simulación
de cambios de fill. No usar el bajo porcentaje de ESPERAR ideal como
objetivo de frecuencia de trading.

**Auditoría.** Reconciliación de las tres ramas contra caja y costes.
Reproducción de ambas ramas en los 3.648 desacuerdos de 608 (timestamp
inicial y final de decisión, ejecución, neto inicial, neto total y número
de trades posteriores). No se consultó 2024/2025 para puntuar.

**Uso posterior.** Unir únicamente las X causales originales por
`input_row` y verificar `utc_ns`. Objetivos continuos: `adv_buy` y
`adv_sell` en USD por cuenta inicial de 10.000; NaN cuando no ejecutable.
Cada rama conserva fill, primera orden, neto posterior, neto semanal y
costes. `stop_utc_ns` es la **última decisión** de la ventana, no una
marca de disponibilidad intrabar. Conservar semanas completas y separar
las ventanas de etiquetas de cualquier período de evaluación. Ningún
campo diagnóstico, señal del actor ni resultado futuro es una entrada.
Sólo evaluar una política aprendida en cuentas cronológicas de una ranura.
El actor de continuación fue entrenado sobre estos años: esta auditoría
no prueba capacidad predictiva fuera de TRAIN.

[Tabla con etiquetas](labels.csv.gz) · [Resultados](RESULT.json) ·
[Por semana](week.csv) · [Por año](year.csv) · [Protocolo](PROTOCOL.md).

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /var/tmp/discrete-sac-probe-venv/bin/python tools/role610_dense.py "$(mktemp -d)" --workers 6
```
