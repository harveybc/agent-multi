# 540. La mayor parte del desacuerdo económico no se explica por el umbral cero

USDJPY a 6 h, los mismos 1.404 orígenes de validación 2022 usados para elegir los campeones de 539. Sin volver a entrenar, escoger semillas, cambiar el requisito de unanimidad ni usar 2023 para evaluar el diagnóstico. Se recargaron cinco encoders y sus diez cabezas; los diez MAE normalizados del monitor reprodujeron los archivados con diferencia máxima absoluta inferior a 1,20 × 10⁻⁷.

| Voto de las cinco semillas, categorías excluyentes | Económica, 1.404 | Económica, 103 a las 09 UTC | Estacional, 1.404 |
|---|---:|---:|---:|
| Mismo lado activo por unanimidad | 69 | 8 | 695 |
| Cinco NOP | 29 | 1 | 0 |
| Hay tanto BUY como SELL activos | 750 | 49 | 709 |
| Un solo lado activo + NOP; las cinco prefieren ese lado antes del filtro de cero | 220 | 12 | 0 |
| Un solo lado activo + NOP; no todas prefieren ese lado antes del filtro | 336 | 33 | 0 |

**Resultado principal.** Hubo 1.306 ventanas económicas con votos distintos. Solo 220 (16,8 %) encajan en la explicación estricta de mismo lado, distinto cruce de cero. En otras 750 hay órdenes activas contrarias; en 336 el desacuerdo de preferencia queda oculto porque las semillas que disienten votan NOP. Incluso a las horas de la estrategia, solo 12 de 94 desacuerdos fueron exclusivamente de umbral. Las categorías no dicen qué orden habría sido rentable.

**¿Votos contrarios pero frágiles?** Para cada fecha con BUY y SELL activos, se buscó si existe al menos un par opuesto cuyos dos votos resistan una perturbación acotada de las salidas, NOP fijo en cero. El radio mediano del par más resistente fue **1,61 pb** (P25 0,63; P75 3,48). En **520/750 (69,3 %)** los dos radios superaron 0,80 pb. En el horario de estrategia fueron 30/49, mediana 1,29 pb. Esta escala equivale a una comisión simulada completa, ya incluida en el target; no se volvió a descontar ni se interpretó como intervalo de confianza. No implica que todas las semillas de esas fechas hayan emitido votos firmes.

**Cuando sí era el umbral:** entre los 220 casos económicos con preferencia común, las medianas del mínimo y el máximo margen frente a NOP por fecha fueron −0,79 y +3,40 pb. En 97/220 había simultáneamente un voto a cada lado de cero más alejado de ±0,80 pb. Ni siquiera este grupo se reduce enteramente a empates numéricos.

**Estabilidad entre pares.** La coincidencia exacta BUY/SELL/NOP de cada una de las diez parejas económicas estuvo entre 521/1.404 (37,1 %) y 786/1.404 (56,0 %); en el control estacional, entre 864/1.404 (61,5 %) y 1.262/1.404 (89,9 %), con solo dos acciones individuales observadas. Estos rangos no comparan rentabilidad ni implican que un objetivo sea intrínsecamente más inestable. El brazo económico produjo entre 107 y 482 compras por semilla; no faltaba la acción BUY en la implementación.

**Decisión:** no mover el umbral, quitar semillas ni pasar a mayoría por estos datos. En 539 cada semilla cambia tanto el encoder como el ajuste de la cabeza; este contraste localiza el desacuerdo en las salidas, no su causa en los pesos. El siguiente aislamiento útil es fijar un encoder y repetir los ajustes económicos emparejados sobre exactamente sus embeddings, con el mismo TRAIN/monitor y distintas semillas de cabeza. Comparar el desacuerdo con el del diseño actual sin mezclar cabezas entrenadas en espacios de encoders incompatibles.

[Protocolo](PROTOCOL.md) (`ac6ac3d6`), [paridad](parity.csv), [categorías](summary.csv), [cuantiles](quantiles.csv), [diez parejas por brazo y corte](pairs.csv), [acciones por semilla](seeds.csv), [detalle por origen](origins.csv.gz) y [salidas individuales](votes.csv.gz). Reproducir con `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.role540_vote_geometry` y `python -m pytest -q tests/test_role540_vote_geometry.py`.
