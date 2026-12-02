# 529. El reajuste de la cabeza no justifica quitar el retorno simple

**Decisión: conservar las 66 entradas para USDJPY H6.** La variante de 65 sin `technical.return_1` conserva `technical.log_return_1`. Mejoró en los cinco pares en el monitor, pero solo en dos al pasar a la segunda mitad de 2019. No pasó la [regla fijada antes de correr](PROTOCOL.md) (commit `b8994a02`). Esto no demuestra que 66 sea superior; no encontramos evidencia estable para sustituirlo por 65.

MAE del incremento estacional a seis horas, en unidades de precio; menor es mejor. Cada celda de MAE es la media de cinco órdenes de lotes, no el MAE de un ensamble. Delta = 65 menos 66.

| Corte | Orígenes | MAE 66 | MAE 65 | Delta | Pares con 65 no peor |
|---|---:|---:|---:|---:|---:|
| Ajuste, julio 2016 a diciembre 2018 | 5.504 | 0,163705789 | 0,163563729 | −0,000142060 | 3/5 |
| Monitor, primer semestre 2019 | 1.104 | 0,099974377 | 0,099817885 | −0,000156492 | 5/5 |
| Selección, segundo semestre 2019 | 1.080 | 0,104755913 | 0,104780071 | +0,000024158 | 2/5 |

En selección, el intervalo descriptivo del 95 % del delta fue [−0,000092826; +0,000146430]: 10.000 remuestreos de las 26 semanas UTC, manteniendo emparejados los dos brazos y los cinco órdenes dentro de cada semana. El delta con las cabezas congeladas en 527 era +0,000028481; reajustarlas redujo esa diferencia observada, sin invertir su signo. Este corte ya intervino en la selección histórica de familias. No se puntuó 2020 ni se midió rentabilidad.

**Qué se entrenó.** Ambas cabezas lineales 208→1 (209 parámetros) partieron de idénticos pesos, semilla 123, con cinco órdenes de lotes emparejados: 7, 31, 71, 123 y 251. Ambos encoders quedaron congelados. AdamW/L1, lote 256, LR inicial 3e-4, decay 0,004, máximo 2.000 épocas, delta 1e-8; paciencia 80 desde época 100; reducción /5 desde época 20, paciencia 20, restaurando campeón y momentos. Las diez corridas terminaron por paciencia (421–525 épocas para 66; 444–494 para 65). Cuatro reducciones registradas por corrida, no necesariamente cuatro tasas reducidas usadas antes de parar.

**Controles.** El encoder compacto recargado acepta 13×65. Sus 7.688 representaciones fueron idénticas a las del modelo 13×66 con ese canal a cero. Antes del reajuste, también coincidieron las predicciones enmascaradas de 527 en ambos cortes de 2019. El control sin ablación reprodujo exactamente los cinco pesos de cabeza, curvas y predicciones de 525.

**Reproducción.** En el entorno CPU de 525, con OMP y OpenBLAS a un hilo: `python -m tools.role529_paired_refit SRC509 DATA_NPZ JOBS509 MODELS512 EXPORT523 ARCHIVO525 ARCHIVO527 OUT`. Verificación del archivo: `python -m pytest -q tests/test_role529_refit_receipt.py`.

[MAE por par](summary.csv) · [época del campeón y parada por corrida](runs.csv) · [curvas](curves.png) · [historial por época](epochs.csv.gz) · [predicciones de selección](paired_family_selection.csv.gz) · [paridad, hashes e intervalos](audit.json).
