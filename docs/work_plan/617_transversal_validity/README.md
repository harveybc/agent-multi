# 617. ¿Aprendimos a reproducir una política rentable cada semana?

Auditoría documental al 8 de diciembre de 2026. Corte de agent-multi: `36a05124`.
Fuentes: [429](../429_SPECIALIST_CHECKPOINT.md), [487](../487_MASTER_PLAN_CHECKPOINT.md),
[535 y actualizaciones hasta 616](../535_MASTER_PLAN_CHECKPOINT.md), [histórico de hallazgos](../generalization/FINDINGS_AND_PROGRESS.md) y [auditoría de 94 estados de entrenamiento](../457_ONE_TICK_AND_META_AUDIT.md).
El [48](../48_PAIRED_CHECKPOINT_DIAGNOSTICS.md) ya distinguía revaluar pesos de volver a aprenderlos; precede al campeón y no es una réplica.
El [índice por ID 299–616](INDEX.md) separa evidencia de entrenamiento, componentes, replay, protocolos, campañas interrumpidas e IDs administrativos. Los IDs y los checkpoints de una trayectoria **no** son el número de entrenamientos independientes. Es una revisión de las fuentes versionadas, no una reejecución de cada binario y archivo privado ni una certificación causal de todas las columnas.

## Respuesta

**Nivel de verificación.** En los JSON de 351 comprobé `cold_exact=true`, cero pasos del optimizador, las 71 columnas/28 grupos y las métricas de cuenta; en los de 311, `original_accounts_exact=true`, cero pasos, y `publication_verified=false`. Contrasté las cifras de fase 1 contra los 20 CSV, no contra recuerdos del chat. El índice recorre los 318 ID inclusive: en 55 filas sólo se consigna el alcance y la fuente, sin transcribir ni certificar una métrica individual. Una propuesta, un piloto detenido y una rama omitida nunca se computan como réplicas. La revisión no descarta defectos de implementación no detectados en las corridas históricas.

**No hay demostración de convergencia y reproducibilidad económica de la política completa en el régimen semanal exigido.** Hay evidencia positiva de reproducibilidad de inferencia, de varias intervenciones sobre componentes y del aprendizaje de algunos objetivos supervisados. No hay un Sharpe validado de un sucesor semanal que se pueda presentar como mejora sobre el del 299. El ranking de «mejores modelos» mezclando tareas, cuentas, años y oráculos sería falso.

| Referencia | TRAIN | Validación | Qué se puede reproducir |
|---|---|---|---|
| [299 / 351](../351_PHASE2_EXIT_AND_ARCHITECTURE_SEARCH.md), SAC EURUSD, 71 entradas / 28 grupos | 2020–23: +16,0582%, Sharpe 0,78197, 745 órdenes | 2024: +18,3699%, Sharpe 2,69071, DD 3,2573%, 207 órdenes (22 BUY / 185 SELL), 59,90% ganadoras | Misma receta, soporte, pesos y motor. 111 vecinos comprobados, no 111 refits. 2024 ya intervino en selección; no es una confirmación externa. |
| [311](../311_COT_IDENTITY_IMPACT.md), mismas horas y mismos pesos, tres columnas COT con identidad EURO FX en lugar de mezcla de contratos | +13,8594%, 575 órdenes | +1,5417%, Sharpe 0,34824, DD 3,9347%, 122 órdenes | Cambiar la fuente cambió 527 decisiones crudas de validación. Reloj legado; no es nuevo ajuste ni prueba de fuga temporal ni de que todo el beneficio fuese COT. |
| [599](../599_critic_fork/README.md), SAC de **61** entradas, continuación nativa en paso 128, semillas 7 / 19 | +0,87 / +63,05% | +14,92 / −3,24%; 186 / 272 órdenes | No es 299 ni una mejora reproducida; el Sharpe comparable no consta en este cuadro de resultados. En [606](../606_forward_sac/README.md), congelados en 2025 sin intervención: −16,51 / −8,79%; tampoco son refits semanales. |

## Qué mejoró realmente

| Prueba | Magnitud y control | Dictamen para el negocio |
|---|---|---|
| [323](../323_KNOWN_TEACHER_COVERAGE.md) y [324](../324_NATIVE_FIT_COVERAGE.md), cantidad de ejemplos | A 8.192 actualizaciones con maestro conocido, regret 0,406730 → 0,152615 con 4× cobertura, mejora 4/4 pares. Con etiquetas reales, 4× bajó RMSE 19,23% medio, pero empeoró regret 5,33% medio. | Sí hay evidencia de que más ejemplos pueden mejorar aprendizaje sin aumentar pasos. Ajustar el valor y elegir la acción correcta son dos resultados distintos; no se midió retorno de cuenta. |
| [303](../303_SELECTED71_SOURCE_VALUE_FLOOR.md), [350](../350_BOUNDED_ACTOR_UTILITY.md) | Restricciones preservaron decisiones y reprodujeron el libro original; las ediciones pequeñas no establecieron otro campeón. | Protección útil contra regresiones locales. Heredar y conservar un comportamiento no es aprenderlo de nuevo. |
| [360](../360_ONLINE_TRANSIENT_RESULTS.md), [368](../368_PRESERVED_CHAMPION_FINE_TUNING.md) | Mismos pesos del 299: greedy +18,37% VAL; tres muestreos categóricos −21,96 a −10,47%. Tras rollback exacto una época cambió 113/128 acciones en la sonda; 94,68% de señales SELL y −21,48% VAL. | Desalineación observable entre comportamiento muestreado y greedy y entre actor y crítico en esos estados. No acredita que bajar LR, editar atención o sustituir sólo la cabeza corrija la causa. |
| [447](../431_GROWING_HISTORY_RETENTION.md), [448–457](../457_ONE_TICK_AND_META_AUDIT.md) | Monitor mixto redujo retrocesos previos de 12 a 7 sólo en la cabeza. En red temporal por semestres, 0/6 finales positivos y activos en 448. En 449, pesos idénticos con otra tabla: +2,10%/99 ventas → −3,92%/209. En 448–451 dropout efectivo 0, WD 0,001. | Mejora parcial de retención y defecto de identidad del checkpoint detectado. No atribuir esos experimentos a una receta regularizada distinta. |
| [458](../458_FULL_TRAIN_PLATEAU.md) y [476](../476_restart/README.md) | 12 fits SELL, cuatro años completos por época, 18.899 ventanas, 3 semillas, 179–245 épocas por paciencia, dropout núcleo 0,3. Transferido/restauración simple: +2,06/−2,10/−3,49%; nuevo/simple: +0,07/−0,79/+3,45%. | Prueba pertinente y con gradientes, no un ensayo de cuatro semanas. Ni transferencia ni ramificación del LR dieron una política calificable; sólo se entrenó este especialista. |
| [523–530](../525_batch_order/README.md), [532–534](../534_matched_encoder/README.md) | USDJPY H6: exportar pesos correctos restaura MAE 0,106077 frente a 0,148628 al reinicializar. Cinco órdenes de lotes: 0,104756 ± 0,000213 en 2019-S2. Extremo a extremo vs fijo, comienzos iguales: diferencia MAE +0,000170, IC [−0,004015; +0,005100]. | Reproducibilidad positiva de un pronóstico estacional y de la exportación. No es reproducibilidad de Sharpe. |
| [597](../597_weights/README.md), [599](../599_critic_fork/README.md) | Entre campeón y época 40, VAL +14,28 → −2,75% y +0,83 → −14,31%; TRAIN final +192,86/+183,14%. Fijar crítico, mismos lotes, redujo cambios de acción 57→18 y 122→45; retorno relativo −1,13 y +2,10 pp. | Menos deriva funcional **sí**; convergencia económica **no**. Intercambios de núcleo, cabeza y atención: ningún módulo explica ambos deterioros por sí solo. 400 y 597 reutilizan trayectorias. |
| [610](../610_dense_openings/README.md)–[616](../616_native_entry_side/README.md) | Recuperadas 19.197 horas ejecutables en 204 semanas, 4.489 ocupadas en la cuenta original. En 611 los seis selectores finales pierden en VAL; en 616 cambiar sólo el lado cuesta 8,20 USD/apertura en promedio vs nativo, pese a +2,44 en TRAIN. | Mejora de cobertura de etiquetas y atribución de decisiones. Sólo entrenaron ventajas sobre encoder congelado; 612–616 no son nuevos entrenamientos. No refuta aprender con una representación distinta o más historia. |

## Reentrenamiento semanal: rectificación

| ID | Qué cambió realmente los lunes | Resultado e inferencia válida |
|---|---|---|
| [443](../431_GROWING_HISTORY_RETENTION.md) | Ridge del abridor, incorporación acumulativa de semanas maduras; encoder e intercepto fijos | Mejoró al fijo en 4/6 pares; 0/6 cuentas semanales positivas. Ni siquiera el signo relativo fue siempre negativo. |
| [468](../468_weekly_audit/README.md) | Predictor corto/largo: encoder y cabeza sí reciben gradiente, sólo una pasada por etiquetas nuevas; LR heredado 4,8e−7, sin monitor semanal | −9,2390% fijo y −9,2327% actualizado, mismas 415 aperturas. Es un ajuste casi inerte, no un refit integral convergente. |
| [495](../495_weekly_calibration/README.md), [558](../558_weekly_forward/README.md) | Offset con sesiones de 28 a 7 días previos; en 558, **umbral** con hasta 13 semanas. No se reentrena la red. | Responden sobre esas calibraciones; no sobre incorporar historia nueva al agente. |
| [559](../559_weekly_closer_refit/README.md) | Ridge de cierre con fit previo **completo** más casos maduros, mismas 1.251 aperturas; no se reajusta el predictor | Refit menos fijo: estado −1.131,92 USD, combinado +131,06 USD. Ambos intervalos incluyen cero; USD contra HOLD a fills fijos, no retorno compuesto. |

No identifiqué un recibo que demuestre que el SAC 299 completo fue reentrenado desde cero con sólo cuatro semanas para esa comparación. Tampoco confundir los 28 días reservados para auditoría por semestre en 431, un bloque de remuestreo, o una ventana para el sesgo de 495 con el TRAIN. **Si se evaluó un entrenamiento de cuatro semanas como sustituto de la historia multianual, no es admisible para el negocio**, independientemente del signo. El histórico no permite afirmar «reentrenar semanalmente empeora».

## Cantidad de datos

En el checkout de `predictor` (`45c92a2d`), lectura independiente de [los CSV de fase 1](https://github.com/harveybc/predictor/tree/45c92a2d/examples/results/phase_1): media aritmética de las seis filas `Validation MAE H1…H6`, columna `Average`, por modelo y tamaño nominal. No se mezclaron TRAIN y validación, ni se reejecutó el predictor.

| Modelo / barras TRAIN | 1.575 | 3.150 | 6.300 | 12.600 | 25.200 |
|---|---:|---:|---:|---:|---:|
| ANN | 0,0017507 | 0,0015485 | 0,0015150 | 0,0004427 | 0,0001577 |
| CNN | 0,0043202 | 0,0015805 | 0,0011130 | 0,0001817 | 0,0001038 |
| LSTM | 0,0029567 | 0,0020003 | 0,0017085 | 0,0013747 | 0,0007618 |
| Transformer | 0,0021375 | 0,0020823 | 0,0015902 | 0,0015025 | 0,0004695 |

Bajó el MAE en los **16/16 aumentos consecutivos**. Es evidencia directa a favor de priorizar historia en esas tareas; no estima cuántos años requiere SAC ni certifica causalidad de los antiguos preprocesadores. Para RL:

- [374](../374_MATCHED_HISTORY_TRAINING.md) diseñó 6/12/24/48 meses con inicio fresco y pasos igualados. [390](../390_HIERARCHICAL_MARKET_PILOT.md) registra la detención de ambos trabajadores. [376](../376_TEMPORAL_ACTOR_LR_CONTRAST.md) preserva una rama corta con TRAIN +349,40% y VAL −56,48%; no representa la curva completa.
- [391](../391_HIERARCHICAL_SAC_PILOT.md): mezcla de replay del 10%, cuatro épocas previstas. [392](../392_FULL_FOUR_PLUS_FOUR.md): diseño sustituido de dos cuentas. Ninguno es el ensayo solicitado de una historia continua 4+4 con todas las entradas y optimización suficiente.
- [397](../397_HISTORICAL_61_PREFIX.md)/[399](../399_CACHED_SAC_SERIES.md): sí hubo historia real 2016–23 frente a 2020–23, pero **61, no 71** entradas, origen de pesos común, prefijo fijo, más actualizaciones por época con más historia y asignación de hardware no cruzada. [404](../404_ROLE_TRAIN.md): especialistas sobre representación fija; H2 2023 reservado para parada. Ninguno identifica el efecto puro de la cantidad de datos sobre el SAC completo.
- [568](../568_history_queue/REPORT.md): USDJPY H6, 5.600 vs 7.701 ventanas reales y control de pasos, dos semillas. Delta MAE +0,0002951 [−0,0038824; +0,0045048]. Es un resultado no concluyente de otro objetivo, **no una refutación** del efecto de más datos en RL. [590–596](../590_block_campaign/REPORT.md) no calificaron el generador en ambos años; 594 quedó sin ejecutar. No sumar años simulados no calificados ni muestras repetidas de replay como años observados.

## Qué autorizaría el siguiente resultado

1. **Congelar el contrato, no los pesos a aprender.** Una receta EURUSD causal común a ambos tamaños de historia, fuente y vintage COT trazables, etiquetas maduras, costes, calendario y una posición. Si sólo hay historia comparable para 61 entradas, comparar 61 vs 61; mantener 299 separado. Documentar fecha inicial y final real por fold, máscara, hash, gradientes y actualizaciones efectivas por módulo.
2. **La unidad experimental es el procedimiento semanal.** Mismos lunes y mismas semanas siguientes en todos los brazos. Al menos cuatro años reales admisibles en cada fit; comparar 4 vs 8 reales sólo si todas las columnas y productores existen en ambos. Separar actualización desde el campeón, reentrenamiento completo y control sin actualización con el mismo inicio y presupuesto declarado. Para aislar el volumen, distinguir igual número de pasos de igual número de recorridos. Datos sintéticos en brazo separado sólo tras calificación conjunta de entradas, precio y desenlace.
3. **Criterio previo, no escoger la curva bonita.** Al menos tres semillas independientes por brazo como mínimo de ingeniería, más de un bloque/régimen posterior, cuenta cronológica continua y actividad mínima predeclarada. Medir por semilla y semana retorno neto, Sharpe con la misma serie y anualización, DD, trades, ocupación y dispersión; exponer además pico, mediana del tramo final y endpoint, época/paciencia/LR, y fallos completos. Estimar diferencias pareadas por bloques de semanas; las semillas no multiplican la historia.
4. **Decisión.** Si no se reproduce un comportamiento activo y estable en ventanas consecutivas, informar «procedimiento no calificado» y mantener abierta la hipótesis de los datos; no clasificar características ni lanzar DEAP de arquitectura sobre un pico. Si hay estabilidad pero no ventaja económica, decirlo por separado. Lo que ya funciona y se conserva: paridad de exportación y libro, pruebas de fuga por corte, controles de actividad, etiquetas densas, medición de deriva funcional, separación primera orden/ventana perdida. No reemplazan la prueba semanal.

No se lanzó entrenamiento ni se modificaron proveedores o cuentas con esta auditoría.
