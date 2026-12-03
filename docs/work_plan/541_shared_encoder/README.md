# 541. Compartir el encoder no resolvió los votos opuestos

USDJPY H6; [protocolo](PROTOCOL.md) fijado en `a498da0e`. Cinco ajustes de la cabeza económica con el mismo encoder completo 7 (primero de la lista de 539). Las 7.004 representaciones de 208 valores reprodujeron el hash archivado en 539/7. Los cinco ajustes compartieron esas representaciones y las mismas etiquetas, no solo la misma arquitectura. Para la cabeza 7 se reprodujeron exactamente el archivo de pesos y escalas, el historial completo de 179 épocas y los 1.404 votos. En el resto varían conjuntamente la inicialización de la cabeza y las permutaciones de lotes, no las entradas. Sin puntuar 2023 ni medir P&L.

| Sobre los mismos orígenes de validación 2022 | 540: encoder por semilla | 541: encoder 7 para todas |
|---|---:|---:|
| BUY y SELL activos, 1.404 ventanas | 750 (53,4 %) | 718 (51,1 %) |
| Conflictos con dos votos opuestos de radio >0,80 pb | 520 | 539 |
| Unanimidad para abrir | 69 | 52 (0 BUY, 52 SELL) |
| Cinco NOP | 29 | 126 |
| Un único lado activo mezclado con NOP | 556 | 508 |
| BUY y SELL activos, 103 ventanas a las 09 UTC | 49 | 55 |
| Unanimidad para abrir a las 09 UTC | 8 | 1 (SELL) |

**Lectura pareada.** Desaparecieron 323 conflictos anteriores y aparecieron 291 en otros orígenes: descenso neto de 32. Diferencia fijo menos anterior −2,28 puntos porcentuales, IC descriptivo semanal 95 % [−10,66; +6,29]. A las 09 UTC desaparecieron 17 y aparecieron 23: +5,83 puntos [−6,80; +18,01]. Se remuestrearon 52 semanas; no se trataron las semillas como cinco mercados. No hay evidencia de una reducción estable ni prueba de equivalencia. La tasa de conflictos resistentes se calcula usando el mismo radio en las salidas de 540, no una perturbación de pesos.

**El desacuerdo puede surgir con entradas internas idénticas.** Las cabezas individuales emitieron entre 94 y 477 BUY y entre 312 y 900 SELL. Ninguna compra fue unánime. Las diez parejas coincidieron exactamente entre 475 y 874 veces de 1.404. Los MAE normalizados de monitor de las cinco cabezas estuvieron entre 1,37969 y 1,40501; pérdidas de magnitud parecida no garantizaron la misma decisión por ventana. No se concluye que todos los encoders sean equivalentes ni que una semilla tenga más rentabilidad.

**Entrenamiento.** Mismos 5.600 orígenes de 2018–2021 y 1.404 del monitor 2022; 66 columnas por 13 observaciones, stride 2. Solo cabeza lineal 208→2, objetivo L1 de márgenes netos estandarizados en TRAIN, AdamW 3e−4 y decay 0,004, lote 256, tope 2.000. Paciencia 80 desde época 100, ReduceLR desde época 20 con espera 20, vuelta al campeón y sus momentos, LR dividido por 5 hasta 4,8e−7. Todas pararon por paciencia y tuvieron cuatro reducciones.

| Semilla | Época campeona / final | MAE monitor normalizado |
|---:|---:|---:|
| 7 | 40 / 179 | 1,40501 |
| 31 | 10 / 179 | 1,37969 |
| 71 | 109 / 189 | 1,39230 |
| 123 | 7 / 179 | 1,38352 |
| 251 | 1 / 179 | 1,38931 |

**Decisión:** no cambiar el encoder global, la unanimidad ni el umbral con esta evidencia. Siguiente contraste acotado: sobre el *mismo* embedding 7, fijar la inicialización y variar solo los lotes; en el brazo recíproco, fijar los lotes y variar solo la inicialización. Comparar las dos tasas de conflicto con 541 antes de diseñar otra arquitectura o política.

[Control reproducido](anchor.json) · [pesos y métricas por corrida](runs.csv) · [curvas](curves.png) · [contrastes pareados e intervalos](paired.csv) · [categorías](summary.csv) · [parejas](pairs.csv) · [votos individuales](votes.csv.gz). Reproducir con `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.role541_shared_encoder`; comprobar con `python -m pytest -q tests/test_role541_shared_encoder.py`.
