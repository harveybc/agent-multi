# 527. Ablación controlada de technical.return_1 en 2019

**Conservar por ahora el inventario de 66 entradas.** En el semestre de selección H2, las cinco cabezas empeoran al anular el retorno de un paso, pero el efecto es pequeño y el intervalo semanal incluye cero. En el monitor H1, las mismas cinco mejoran al anularlo. Hay acuerdo entre lecturas en cada corte, no evidencia de una contribución estable en el tiempo.

| Corte | Ventanas | MAE intacto | MAE sin canal | Delta sin − con (IC semanal 95 %) | Cabezas empeoran / mejoran | Semanas empeoran / mejoran |
|---|---:|---:|---:|---:|---:|---:|
| 2019-H2, selección (primario) | 1.080 | 0,104756 | 0,104784 | +0,000028 [−0,000103; +0,000161] | 5 / 0 | 12 / 14 |
| 2019-H1, monitor (diagnóstico) | 1.104 | 0,099974 | 0,099828 | −0,000147 [−0,000405; +0,000037] | 0 / 5 | 6 / 20 |

MAE del incremento estacional H6 en unidades de precio USDJPY. Se promediaron diferencias de error de cinco cabezas en los mismos orígenes, no pronósticos. El delta agregado pondera por ventana y por magnitud del cambio, no por votos semanales. En H2, cada delta individual está entre +0,000014 y +0,000042. El cambio absoluto medio de pronóstico fue 0,001019 en H2 y 0,001381 en H1: la red sí responde al canal. No es un empate funcional. Un intervalo que contiene cero tampoco prueba equivalencia.

**Controles.** Mismas cinco cabezas de 525, encoder con offset de 523 cargado en el banco funcional usado para inferencia. Error máximo del control intacto frente a 525: cero en ambos cortes. La máscara vacía siguió el mismo camino de copiado que la ablación y reprodujo los bits de los pronósticos. La máscara activa solo anuló el canal ya normalizado en los 13 lags; cambió las 2.184 ventanas y dejó idénticos los otros 65 canales, incluido el log-retorno de un paso. Sin ajuste, sin eliminar ramas físicamente y sin consultar resultados de 2020. Intervalos descriptivos con 10.000 remuestreos de 26 grupos semanales por semestre.

**Siguiente contraste propuesto:** mantener estas mismas ventanas y pesos, y comparar las cuatro combinaciones de presencia de `technical.return_1` y `technical.log_return_1` (ninguno anulado, cada uno solo y los dos anulados). Restar los dos efectos individuales del efecto conjunto para medir interacción en el MAE. Esto distingue una posible sustitución entre canales de una variación temporal del efecto; no asumir redundancia ni usar el resultado para seleccionar en 2020.

[Protocolo sellado](PROTOCOL.md) (10d610b4), [resultados por cabeza](summary.csv), [atribución semanal](weekly.csv), [controles e intervalos](audit.json), [predicciones H1](paired_early_stop.csv.gz) y [H2](paired_family_selection.csv.gz). Reproducir en CPU con el entorno 525: `python -m tools.role527_paired_ablation SRC509 DATA_NPZ JOBS509 MODELS512 EXPORT523 HEADS525 OUT`. Verificación independiente de las métricas guardadas: `python -m pytest -q tests/test_role527_ablation_receipt.py`.
