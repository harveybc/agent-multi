# 524. Cinco inicializaciones de una cabeza sobre el mismo encoder compacto

**Pasa el criterio predeclarado:** cinco de cinco campeones vencen a la persistencia del incremento estacional H6 en los dos cortes históricos. Los cinco también vencen a la cabeza fija de 523 en ambos. Repetir la semilla 123 reprodujo exactamente trayectoria, pesos y predicciones. Esto identifica estabilidad frente a **inicialización de la cabeza** con el mismo orden de lotes; no equivale a estabilidad del entrenamiento completo, pronóstico de precio ejecutable o P&L.

| Corte, MAE en unidades de precio USDJPY | Ventanas | Persistencia | Cabeza de 523 | Media refit ± DE muestral (5 semillas) | Mínimo–máximo |
|---|---:|---:|---:|---:|---:|
| Ajuste: julio 2016–diciembre 2018 | 5.504 | 0,175308 | 0,169978 | 0,163824 ± 0,000237 | 0,163401–0,163952 |
| Monitor: 2019-H1 | 1.104 | 0,106176 | 0,102789 | 0,100089 ± 0,000062 | 0,100011–0,100150 |
| Selección anterior de familias: 2019-H2 | 1.080 | 0,109100 | 0,106077 | 0,104703 ± 0,000136 | 0,104613–0,104939 |

La desviación mide dispersión entre inicializaciones en las mismas fechas, no incertidumbre de generalización. El monitor eligió los campeones; H2 no intervino en la parada pero sí en la elección anterior de las 66 entradas. No son cuatro años de ajuste ni se usaron 2020–2024. El encoder y sus buffers de 523 se recargaron en el banco de parámetros empleado por la inferencia: mismos 13 pasos, stride 2, 208 activaciones, misma escala 0,83714062. Solo los 209 parámetros de la cabeza recibieron gradiente. En CPU se almacenaron los embeddings completos una sola vez y se recorrió todo TRAIN en cada época. Hashes, fechas y controles de paridad en [audit.json](audit.json).

| Semilla inicial | Mejor época / final | MAE monitor | MAE 2019-H2 |
|---|---:|---:|---:|
| 7 | 372 / 452 | 0,100150 | 0,104696 |
| 31 | 372 / 452 | 0,100146 | 0,104622 |
| 71 | 372 / 452 | 0,100100 | 0,104613 |
| 123 | 372 / 452 | 0,100011 | 0,104644 |
| 251 | 426 / 506 | 0,100041 | 0,104939 |

Las cinco pararon por paciencia 80, no por tope. El mejor monitor de las diez primeras épocas estaba entre 0,10564 y 0,10593: ninguna recuperó su mejor resultado de un transitorio inicial. Cuatro comparten época campeona **y orden de lotes**, no exactamente los mismos pesos o predicciones. Entre diez pares, distancias L2 de los 209 pesos/sesgo 0,892–1,122; diferencia absoluta media entre predicciones H2 0,000801–0,002911. No es identidad de decisiones ni prueba de convergencia a un único óptimo.

AdamW, L1, lote 256, LR inicial 3e-4, decay 0,004, delta 1e-8, hasta 2.000 épocas. ReduceLR espera 20 desde época 20 y restaura campeón y momentos de AdamW; la parada cuenta desde época 100. En cada corrida hubo cuatro reducciones sin otro campeón después de la primera reducción. La cuarta ocurrió al agotarse la paciencia de parada: **último LR usado en un lote 2,4e-6; LR final registrado 4,8e-7, sin actualizaciones a ese nivel**. No atribuir la mejora a la restauración ni a ese piso.

**Decisión.** Conservar esta receta como referencia para medir reproducibilidad. Antes de otra pasada de selección, el siguiente contraste que aísla un factor es mantener la inicialización fija y variar las permutaciones de los lotes; así se comprueba si importó el orden común que aquí hizo coincidir cuatro campeones. Sin elegir semilla por H2, sin modificar el encoder ni reabrir la regla de trading.

[Protocolo previo](PROTOCOL.md) (b278748b), [curvas TRAIN y monitor](curves.png), [resultados por corrida](runs.csv), [historial por época](epochs.csv.gz), [comparación por pares](pairs.csv). Los cinco archivos head_SEMILLA.npz y la réplica conservan peso y sesgo. Las predicciones de cada campeón y sus etiquetas se guardan por corte. Reproducción: `python -m tools.role524_head_seeds SRC509 DATA_NPZ JOBS509 MODELS512 EXPORT523 OUT` en el entorno CPU de 523, con OMP y OpenBLAS a un hilo. Verificar los recibos con `python -m pytest -q tests/test_role524_head_receipt.py`.
