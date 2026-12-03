# 546. El desplazamiento de USDJPY ya es visible antes del primer extractor

[Protocolo previo](PROTOCOL.md), `65c75bde`. Se instrumentó el forward real en
CPU, sin gradientes ni cambios de pesos. Encoder 7/66, 13 pasos, stride 2. Los
208 valores finales por fecha reprodujeron el hash de 541 sobre las 7.004
ventanas. No se usaron márgenes BUY/SELL para definir ni ordenar el diagnóstico.

**Control temporal.** Límites por canal y posición obtenidos sólo de las 4.180
ventanas 2018–20. Cada celda es el porcentaje de ventanas con al menos una
coordenada fuera del intervalo observado. Comparar **años dentro de la misma
fila**; la tasa por sí sola no mide ganancia entre capas de distinta anchura.

| Lugar observado | 2021 (1.420) | 2022 (1.404) |
|---|---:|---:|
| Entradas técnicas | 28,7 % | 100,0 % |
| Entradas EMD | 24,7 % | 100,0 % |
| Entradas fracdiff | 1,0 % | 77,2 % |
| Entradas Hilbert | 2,0 % | 16,0 % |
| Salida extractor técnico | 6,7 % | 62,3 % |
| Salida extractor EMD | 3,5 % | 70,4 % |
| Salida extractor fracdiff | 1,0 % | 66,6 % |
| Salida extractor Hilbert | 3,9 % | 2,1 % |
| Fusión activada, incluido offset | 3,7 % | 75,0 % |
| Después de atención | 3,0 % | 74,4 % |
| Núcleo, bloque 1 | 2,4 % | 74,2 % |
| Núcleo, bloque 2 / embedding escalado | 2,7 % | 72,8 % |

En el embedding el cambio 2022 menos 2021 fue +70,1 puntos porcentuales
(IC semanal descriptivo 95 % [+58,3; +80,8]). En el extractor Hilbert
fue −1,8 puntos [−6,9; +3,2]. Este control temporal es interno: no es una
prueba independiente de la elección anterior del encoder.

**Reconciliación con 545.** Ampliando la referencia hasta fines de 2021
(5.600 ventanas), 1.378/1.404 ventanas de 2022 ya cruzaban un extremo en
alguna entrada; las 26 restantes no cruzaron ningún extremo en las etapas
medidas. Las 1.000 ventanas fuera en el embedding sin rotar y las 1.063
fuera en la base principal de 545 tenían una violación anterior en entradas.
Esto ubica la primera violación observable, no la causa del exceso de MAE:
el indicador de entrada por sí solo marca casi todo el año.

**Qué cambió.** SMA y EMA de 200 cruzaron sus respectivos extremos en
1.347 ventanas cada una; el residuo EMD, en 1.346; fracdiff d=0,4, en
1.075. En contraste, el cociente cierre/SMA de 200 sólo lo hizo en 91,
el retorno de un paso en 61 y RSI de 14 en nueve. No son recuentos
aditivos. En conjunto, las coordenadas técnicas fuera de límites fueron el
22,67 % del total técnico en 2022, y las EMD, el 27,81 %; por tanto no es
sólo una alarma ocasionada por una coordenada entre cientos. Ninguna ventana
violó una coordenada constante de la referencia completa. El detalle de
severidad (exceso RMS sobre el límite en unidades de desviación de referencia)
está en [stages.csv](stages.csv).

**Decisión.** Priorizar la dependencia del nivel del precio y la escala de
sus derivados antes que cambiar atención, LR o arquitectura. Primero
reconciliar SMA/EMA y retorno contra precio, reloj y escalador originales,
y verificar procedencia del residuo EMD y fracdiff. Si las transformaciones
son correctas, contrastar explícitamente niveles frente a representaciones
relativas causales con ajuste sólo en TRAIN y control idéntico. No sustituir
unidades bajo los pesos congelados y tratarlo como solución entrenada.
Este diagnóstico no elimina columnas, no evalúa P&L y no usó 2023.

[Por columna](features.csv) · [por ventana](windows.csv.gz) · [primera etapa](first.csv)
· [deltas e intervalos por módulo](changes.csv).

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m tools.role546_stage_shift
python -m pytest -q tests/test_role546_stage_shift.py tests/test_role545_embedding_support.py tests/test_role544_deterministic_lad.py
```
