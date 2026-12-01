# 525. Cambiar el orden de los lotes mueve al campeón, no elimina la ventaja

**USDJPY H6, cinco permutaciones nuevas:** 5/5 campeones mejoran tanto la persistencia como la cabeza fija de 523 en ambos cortes de 2019. No incluyen el control 20261123 ni la réplica del orden 123. La cabeza lineal partió de los mismos 209 parámetros en cada corrida; las seis permutaciones iniciales distintas tienen huellas distintas. El control con el orden original reproduce los pesos, las curvas por época y las predicciones por origen de la corrida 123 de 524. Repetir el nuevo orden 123 también da resultados idénticos.

| Corte | Ventanas | Persistencia | Cabeza 523 | Media de 525 ± DE muestral | Rango 525 |
|---|---:|---:|---:|---:|---:|
| Ajuste julio 2016–diciembre 2018 | 5.504 | 0,175308 | 0,169978 | 0,163706 ± 0,000384 | 0,163379–0,164279 |
| Monitor 2019-H1 | 1.104 | 0,106176 | 0,102789 | 0,099974 ± 0,000065 | 0,099903–0,100078 |
| Selección histórica de familias 2019-H2 | 1.080 | 0,109100 | 0,106077 | 0,104756 ± 0,000213 | 0,104442–0,104952 |

MAE del incremento estacional H6 en unidades de precio, no MAE del precio ejecutable. H2 no se usa para parar o escoger semilla pero ya intervino en la elección de las 66 entradas. Las DE comparan entrenamientos, no mercados independientes.

| Semilla del orden (inicialización 123 fija) | Campeón / última época | MAE monitor | MAE H2 | Último LR realmente usado |
|---|---:|---:|---:|---:|
| 7 | 369 / 449 | 0,099986 | 0,104633 | 2,4e-6 |
| 31 | 341 / 421 | 0,100078 | 0,104442 | 2,4e-6 |
| 71 | 445 / 525 | 0,099953 | 0,104952 | 4,8e-7 |
| 123 | 414 / 494 | 0,099903 | 0,104859 | 2,4e-6 |
| 251 | 439 / 519 | 0,099952 | 0,104895 | 4,8e-7 |

En 524, cuatro inicializaciones distintas con el mismo orden llegaron al campeón en la época 372. Aquí las cinco épocas son distintas, y ninguna es temprana. El orden cambia la trayectoria aun manteniendo los pesos iniciales idénticos. La DE de H2 fue 1,57 veces la obtenida al variar solo la inicialización en 524; en el monitor, 1,05 veces. Esto no es una descomposición de varianza ni una garantía sobre otras inicializaciones. Las diferencias absolutas medias por par de predicciones H2 abarcan 0,000722–0,004122; la distancia L2 de pesos finales abarca 0,0867–0,9297. No son modelos idénticos pese a la estabilidad del resultado agregado.

**Parada y LR.** Las cinco terminaron por paciencia 80; hubo cuatro reducciones en cada una. En dos órdenes (71 y 251) el mejor monitor apareció una época después de una restauración y se llegó a utilizar el piso del LR. Eso no demuestra que restaurar sea mejor que no hacerlo. En los otros tres, la última reducción coincidió con la parada. No hay razón en esta prueba para elevar el tope de 2.000 épocas.

**Decisión.** No escoger un orden por el MAE de 2019-H2 ni reabrir SELL H6. La estabilidad de esta cabeza ya se comprobó por inicialización y por orden en estos cortes. Antes de otra pasada costosa del floating, el paso informativo es evaluar los cinco campeones intactos y la persistencia en un tramo cronológicamente posterior que no se haya usado para ajustar esta cabeza, sin escoger una semilla por el resultado ni presentarlo como un mercado inédito para todo el proyecto.

**Evidencia.** [Protocolo previo](PROTOCOL.md) (`4faadef2`), [curvas TRAIN/monitor](curves.png), [resultados y huellas por corrida](runs.csv), [curvas completas con LR y paciencia](epochs.csv.gz), [comparación por pares](pairs.csv) y [recibo de identidad de datos, escalas y encoder](audit.json). Se conservan las siete cabezas y predicciones por origen en cada corte.

Reproducción en el entorno CPU de 524: `python -m tools.role524_head_seeds SRC509 DATA_NPZ JOBS509 MODELS512 EXPORT523 OUT --order-control ARCHIVO524` con OMP y OpenBLAS a un hilo. Solo la cabeza se entrena, usando todas las ventanas de TRAIN en cada época. Mismos embeddings, target y configuración del [protocolo 524](../524_head_seeds/PROTOCOL.md): AdamW/L1, lote 256, LR 3e-4, decay 0,004, delta 1e-8, paciencia 80 desde época 100 y reducción /5 con restauración de pesos y momentos tras paciencia 20 desde época 20. Verificación de archivos: `python -m pytest -q tests/test_role524_head_receipt.py`.
