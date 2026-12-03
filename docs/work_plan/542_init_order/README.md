# 542. La inicialización de la cabeza, no el orden de los lotes, explica la mayor diferencia de lado en este contraste

[Protocolo previo](PROTOCOL.md), `7fc7fab2`. Dos conjuntos de cinco cabezas económicas. Mismos 5.600 ejemplos de 2018–21, 1.404 del monitor 2022, encoder 7 congelado, embeddings de 208 valores de 541 y etiquetas de margen neto BUY/SELL. Un par 7/7 compartido, ajustado dos veces de manera independiente. Sin cambiar la arquitectura, el árbitro ni el umbral; no se puntuó 2023, P&L ni desempeño de demo.

| Ventanas en validación | Varía inicio; lotes 7 | Inicio 7; varían lotes | Ambos varían (541) |
|---|---:|---:|---:|
| BUY y SELL activos (1.404 orígenes) | 683 | 0 | 718 |
| BUY y SELL activos a las 09 UTC (103 orígenes) | 54 | 0 | 55 |
| Dos lados opuestos con radios >0,80 pb | 509 | 0 | 539 |
| Consenso BUY / SELL | 0 / 75 | 106 / 695 | 0 / 52 |
| Cinco NOP | 133 | 508 | 126 |
| Un lado activo mezclado con NOP | 513 | 95 | 508 |

**Contraste pareado.** Variar solo la inicialización aumentó la fracción de ventanas con ambos lados activos en **48,65 puntos porcentuales** frente a variar solo lotes (IC semanal descriptivo 95 % [40,48; 56,71]). A las 09 UTC: +52,43 puntos [41,75; 62,50]. Frente a variar ambos factores en 541, variar solo el inicio produjo 35 conflictos menos netos: desaparecieron 51 y aparecieron 16. No son cinco muestras de mercado: son cinco cabezas sobre las mismas fechas, agrupadas en 52 semanas para el intervalo.

**Interpretación.** La inicialización es la primera palanca que conviene investigar para la estabilidad de lado con este encoder y procedimiento. Fijar lotes no eliminó el desacuerdo; fijar el inicio 7 dejó 95 desacuerdos entre una orden y NOP, pero ninguna compra enfrentada a una venta, y no colapsó la actividad a NOP. El MAE normalizado de validación fue 1,38028–1,40501 con inicios distintos y 1,40315–1,40501 con el mismo inicio: estabilizar el voto no equivale a bajar el error, ganar dinero ni demostrar que el entrenamiento converge al mismo óptimo. No se identifica el efecto de cualquier otro inicio fijo ni se descartan interacciones no medidas.

**Entrenamiento y controles.** Diez ejecuciones CPU (nueve combinaciones únicas). AdamW, L1, lote 256, decay 0,004, LR inicial 3e−4, hasta 2.000 épocas. Parada con espera 80 desde época 100; ReduceLR con restauración del campeón y de sus momentos, paciencia 20 desde época 20 y división por cinco. Todas finalizaron por paciencia en la época 179, con cuatro reducciones; LR final registrado 4,8e−7. Campeones en el orden de semillas 7,31,71,123,251: 40/9/2/9/40 (varía inicio) y 40/60/2/2/2 (varían lotes). En ambos brazos el caso 7/7 reproduce el archivo de pesos y escalas, las 179 filas de historial y los márgenes del control de 541. Se verificaron para cada corrida los hashes de los parámetros iniciales efectivos y de cada permutación realmente usada.

**Siguiente contraste recomendado:** con los mismos embeddings, comparar el arranque aleatorio actual con un arranque neutro (pesos y sesgos cero en las dos salidas estandarizadas, lo que predice inicialmente las medias de TRAIN), sin modificar la receta de aprendizaje. Medir actividad por lado, desacuerdos, evolución de los márgenes desde la época cero y error frente al control constante de TRAIN. Al ser una cabeza lineal con objetivos distintos para BUY y SELL, el arranque neutro no impone que ambas salidas aprendan lo mismo. No elegir la semilla 7 como estrategia solo porque la réplica es estable.

[Comparaciones e IC](paired.csv) · [épocas y hashes](runs.csv) · [curvas TRAIN/monitor](curves.png) · [detalle con inicio variable](init/) · [detalle con lotes variables](order/). Reproducir con `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.role542_init_order` y `python -m pytest -q tests/test_role542_init_order.py`.
