# 533. El encoder congelado sigue siendo la referencia

**USDJPY, incremento estacional a seis horas, 2021-S1.** No se acreditó que entrenar toda la red mejorara a ajustar solo la cabeza. El congelado obtuvo menor MAE medio y las cinco corridas superaron a persistencia. La diferencia directa entre procedimientos varía de mes a mes y su intervalo incluye cero; no se ha demostrado superioridad estable ni equivalencia.

| Procedimiento | MAE medio | Reducción vs persistencia | Corridas que baten a persistencia | Rango de MAE |
|---|---:|---:|---:|---:|
| Persistencia del nivel estacional | 0,104585 | referencia | | |
| Encoder fijo 523, cabezas 525 | 0,099046 | 5,30 % | 5/5 | 0,098985 a 0,099143 |
| Extremo a extremo 532, 66 entradas | 0,100478 | 3,93 % | 4/5 | 0,097528 a 0,105699 |

**Contraste directo.** Delta = MAE completo menos congelado, +0,001432; IC descriptivo semanal 95 % [−0,002363; +0,006132]. El error de magnitud del completo fue menor (delta −0,000805), pero su penalización adicional por signo opuesto fue mayor (+0,002237). Las dos contribuciones suman el delta; ninguna por separado tiene un intervalo que excluya cero. Frente a persistencia, ahorro absoluto medio del congelado +0,005540 [0,000613; 0,010720], y del completo +0,004108 [−0,002744; 0,010793]. No deducir una diferencia entre procedimientos a partir de sus intervalos separados contra persistencia.

El congelado ganó en febrero, marzo y mayo; el completo en enero, abril y junio. La mejor corrida individual fue de extremo a extremo, pero también la peor. No elegir ninguna por el resultado de este semestre. En 525 las cinco cabezas aprendieron sobre **un mismo encoder** y con inicialización de cabeza fija; en 532 también cambió la inicialización por corrida. El rango observado no separa variabilidad por lote de variabilidad por inicialización.

**Paridad:** 1.864 filas de sesión, 1.240 con ventana válida para inferencia, 1.084 con destino puntuable. Coincidieron exactamente timestamps y etiquetas de 532, sin descartar discrepancias por intersección. Mismas huellas de encoder, datos y cabezas que en 526; se verificaron las predicciones históricas de 525 antes de inferir. El remuestreo conserva los cinco pronósticos de cada procedimiento para cada fecha en 26 semanas; no se promediaron predicciones para formar un ensamble. No hubo entrenamiento, selección de semillas, P&L ni acceso a un semestre posterior.

**Decisión:** conservar 66 y el procedimiento congelado como referencia. Para distinguir si *aprender el encoder* cambia el resultado, el contraste informativo es partir de pesos de encoder y cabeza idénticos en cada par, mismos lotes y monitor, y variar únicamente si se permite actualizar el encoder. Esta comparación de procedimientos no lo aisló.

[Protocolo previo](PROTOCOL.md) (`c39fa80f`), [intervalos](comparison.json), [corridas](runs.csv), [meses](months.csv), [pérdidas por fecha](origin_losses.csv.gz), [predicciones congeladas](forward/evaluated.csv.gz) y [cobertura y paridad](forward/audit.json).

Reproducción en el entorno CPU de 526: `python -m tools.role533_compare_procedures SRC509 DATA_NPZ JOBS509 MODELS512 EXPORT523 HEADS525 ARCHIVE526 ARCHIVE532 OUT`. Verificación independiente: `python -m pytest -q tests/test_role533_procedures.py`.
