# 505. Compatibilidad del contrato estacional para cuatro pares

**Decisión:** no usar H6 solo como sustituto implícito del camino largo, no extrapolar costes entre pares y no lanzar ajustes H48 con la ventana Option 3. La limitación es del contrato de datos y acción, no del optimizador de pesos de cartera. No se entrenaron modelos, no se cambió un proveedor, no se tocó el holdout de los tres modelos nuevos para producir otra predicción.

## Qué estrategia se verificó

El [plugin histórico de precio](https://github.com/harveybc/heuristic-strategy/blob/e0a1c2b/app/plugins/plugin_long_short_predictions.py) calcula geometría con el recorrido largo y tiene salidas dependientes de la variante con pronósticos cortos/largos. No es una política calibrada sobre un único incremento estacional. También existe un [comparador de bloques B6](https://github.com/harveybc/heuristic-strategy/blob/e0a1c2b/app/short_horizon/strategies.py), pero consume varios puntos (2, 3, 4, 6); otras variantes usan extremos y orden de toque. B6 no significa que se validara con sólo la salida H6. En los artefactos y ramas revisados no se identificó un libro de cuatro activos para una política estacional escalar validada.

La adaptación estacional que sí tiene libro y política congelada es [467](../467_forward_gate/README.md). Usa 6/24/48 para geometría, TP, SL y q; con posición recorre las predicciones disponibles de 1/2/3/4/5/6/24/48 en orden. En la variante sellada sólo opera el aviso anticipado de SL; la protección, el TP y el cierre obligatorio siguen en el simulador. Ingresos de predicción: incrementos estacionales en unidades de precio. El resultado no es una estimación calibrada del PnL neto en USD por USD de margen, como la que requiere 504.

**Control positivo EURUSD 2024:** con el tensor real archivado del encoder afinado se reprodujo el libro completo de 415 operaciones fila por fila (tolerancia numérica absoluta 1e-8), retorno −9,2390 %, DD al cierre horario 23,3542 %. Con sólo los tres largos se reprodujo también el mismo libro, incluso los 19 cierres anticipados: esto es una propiedad observada de ese archivo y política, no que los cortos sean siempre inútiles. Con sólo H6, sin cambiar la política, hubo **0 aperturas** en los mismos 3.627 orígenes: el abridor requiere los tres largos finitos. No es un retorno económico del predictor H6.

## Qué falta en los otros activos

Se inspeccionaron la declaración y los checkpoints de [Option 3](https://github.com/harveybc/predictor/blob/3a2bbf4e/tools/retsu_phase1/OPTION3_SELECT_PLAN.md). Para USDCHF, USDJPY y NZDUSD cada salida archivada describe una sola magnitud H6. La rutina de holdout guardó el resumen por activo; no encontramos en esas carpetas una cinta horaria de ofertas netas BUY/SELL. Ampliar a la interfaz completa supone siete horizontes adicionales por par (no necesariamente siete redes). Si se toma la observación de 467 sobre los cortos sólo como hipótesis, los dos largos ausentes siguen siendo 24 y 48 h.

**Prueba de soporte, no de calidad:** se leyeron los arrays reales de las 114 columnas iniciales, con ventanas finitas no nulas, 13 observaciones con stride 2 y continuidad. Para cada horizonte se exigió que el extremo futuro estuviera en la misma secuencia continua y maduro antes del corte. La máscara H6 se contrastó con la oficial. Para los otros horizontes los conteos son techos por reloj/entradas, no certifican etiquetas STL finitas ni desempeño.

| Par | H24 ajuste / monitor | H48 ajuste / monitor | Mínimo por receta |
|---|---:|---:|---:|
| USDCHF | 8.494 / 550 | 337 / 22 | 1.575 / 200 |
| USDJPY | 8.485 / 550 | 337 / 22 | 1.575 / 200 |
| NZDUSD | 8.485 / 550 | 337 / 22 | 1.575 / 200 |

Sesión martes 09:00 a viernes 09:00 UTC: 72 h entre extremos. Las 24 h de historia requeridas más 48 h futuras ocupan toda la sesión: como máximo un origen H48 por semana. Esto no se arregla con más épocas ni ampliando sólo TRAIN si el monitor sigue siendo semestral.

## Variantes explícitas, sin optimización

En EURUSD se cambió **sólo para estos brazos** la lista de horizontes del abridor; el cerrador sólo recibió los puntos disponibles. Con un único punto favorable no hay retroceso previo observable: el SL parte del suelo ATR de la política sellada. Estrategia de cuenta, calendario, costes y coeficientes son los de 467, sin DEAP. Pronósticos cronológicos 477 verificados por hash, no los nuevos modelos Option 2/3 de Retsu. Una cuenta por año con 10.000 USD. Años históricos ya estudiados, solapados con el desarrollo de los coeficientes; no confirmación prospectiva.

| Año | Original neto | H6: operaciones | H6 neto | H6 DD | H6 y H24 neto (exploratorio) |
|---|---:|---:|---:|---:|---:|
| 2020 | −47,20 % | 93 | −1,44 % | 6,32 % | −40,42 % |
| 2021 | −19,06 % | 88 | −2,22 % | 4,11 % | −12,75 % |
| 2022 | −21,41 % | 157 | −4,82 % | 9,00 % | −17,59 % |
| 2023 | −7,68 % | 77 | −1,76 % | 5,26 % | −5,49 % |

H6 aprendido: 415 operaciones, 204 ganadoras y **un solo cierre anticipado** en cuatro años. Persistencia: 0 operaciones. Con H6 ideal hubo entre 402 y 439 operaciones y 45–74 cierres anticipados por año, con retorno positivo en los cuatro. El oráculo sólo se compara contra el brazo aprendido en el mismo soporte de etiquetas, no se usa como señal desplegable. Esto separa un problema de contrato (467 no admite H6 solo) de un resultado económico (permitírselo no hizo rentable a estos pronósticos históricos).

**Siguiente insumo útil para Retsu:** exportar inferencia H6 de los cuatro *checkpoints actuales* sobre orígenes fijados por pasado disponible y máscara de negocio, **no filtrados por existencia de la etiqueta futura**; incluir timestamp de disponibilidad, unidad, checkpoint y costes ejecutables por par. Comprobar primero si H6 anticipa movimientos del precio negociado suficientes para superar costes frente a persistencia y reloj en un tramo de desarrollo, distinguiendo calibración de evaluación. No encargar 21 salidas ni variar la ventana de 13 observaciones por estos resultados. Sin estrategia multiactivo calificada, no se reportan retornos de un portafolio ni se reabre SAC.

[Replay](replay.json), [conteos por horizonte](support.json), [cuentas con controles](scalar.csv). Reproducción: `python -m tools.role505_replay SRC MARKET RECIPE PRED OUT_JSON`, `python -m tools.role505_scalar_check SRC MARKET RECIPE FOLDS477 OUT_CSV` (rutas de 461, 467 y 477); `python tools/role505_option3_clock.py OPTION3_ARCHIVE` imprime el JSON de soporte sin cargar una red.
