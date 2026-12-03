# 534. Actualizar el encoder mejora el tamaño estimado, no el MAE total de forma estable

USDJPY, incremento estacional H6. Se aisló la decisión de permitir gradientes en el encoder con 66 entradas. **Mantener el encoder congelado como referencia.** En 1.084 orígenes idénticos de 2021-S1, el MAE medio del completo fue 0,100478 frente a 0,100307 del congelado emparejado y 0,104585 de persistencia. Delta completo menos congelado +0,000170, IC descriptivo del 95 % [−0,004015; +0,005100]. No se establece superioridad estable ni equivalencia.

| Semilla | Campeón / última época, fijo | Campeón / última época, completo | MAE fijo | MAE completo |
|---:|---:|---:|---:|---:|
| 7 | 142 / 222 | 4 / 179 | 0,098956 | 0,098804 |
| 31 | 105 / 185 | 9 / 179 | 0,101855 | 0,097528 |
| 71 | 75 / 179 | 18 / 179 | 0,099477 | 0,100678 |
| 123 | 103 / 183 | 13 / 179 | 0,100938 | 0,105699 |
| 251 | 237 / 317 | 20 / 179 | 0,100312 | 0,099680 |

El completo gana en tres pares, pero solo 4/5 baten a persistencia; 5/5 con el fijo. Los campeones fijos aparecen entre épocas 75 y 237, los completos entre 4 y 20. Todos terminaron por paciencia 80 con cuatro reducciones y restauración. No es evidencia de convergencia universal: describe esos datos, semillas, LR y criterio de parada.

**Dirección y tamaño.** El MAE se puede descomponer exactamente en el error entre magnitudes y una penalización adicional cuando los signos son opuestos. Permitir cambiar el encoder redujo el primer término en 0,004590 (delta −0,004590; intervalo [−0,007991; −0,000648]) pero aumentó el segundo en +0,004760 [0,001972; 0,007677]. El acierto bruto de signo fue 62,42 % para completo y 58,49 % para fijo; la magnitud absoluta media predicha fue 0,05128 y 0,02844, respectivamente. Por tanto no confundir el coste de equivocarse con la frecuencia del error. Los intervalos son por 26 semanas, descriptivos y no ajustados por multiplicidad; no son incertidumbre sobre inicializaciones nuevas. No hay medición de rentabilidad.

**Comprobaciones.** Se reprodujo exactamente la primera época de cada control de 532 (TRAIN y monitor), su orden inicial, la identidad de pesos y buffers antes del paso y la primera actualización de la cabeza. El completo sí modificó el encoder, el fijo no: se verificó el hash de todo el encoder en cada campeón contra su propio inicio. Las representaciones fijas pasaron paridad exacta en todos los lotes de control (incluido el último de 128); no se entrenó sobre menos datos. Se reusaron cinco brazos completos de 532 y se entrenaron cinco fijos nuevos, con la misma secuencia de lotes hasta la parada propia. Las cinco predicciones completas recargadas coincidieron por origen con 532. El congelado histórico de 525 no es el brazo fijo de este contraste.

**Siguiente diagnóstico de bajo coste:** cruzar, por semilla y fecha, el signo del fijo con el tamaño del completo y viceversa. Comparar las cuatro combinaciones, sin reajustar ni elegir semilla: la descomposición de pérdida por sí sola no dice qué combinación pronosticaría mejor. Un resultado en este semestre sería diagnóstico, no confirmación nueva.

[Protocolo previo](PROTOCOL.md) (`effd9ee6`), [campeones y MAE](runs.csv), [huellas iniciales](starts.csv), [curvas por época](curves.csv.gz), [predicciones individuales](predictions.csv.gz), [intervalos](result.json). Se incluyen pesos y gráficos de las cinco cabezas con encoder fijo; los controles completos permanecen en [532](../532_paired_e2e/README.md).

Reproducir en el mismo entorno CUDA de 532: `CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.role534_matched_encoder RUNTIME DATA_NPZ JOBS509 MODELS512 RUN_NUEVO`. Pruebas del archivo: `python -m pytest -q tests/test_role534_matched_encoder.py`.
