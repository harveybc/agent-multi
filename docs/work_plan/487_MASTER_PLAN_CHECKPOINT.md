# 487. Checkpoint del plan maestro y sus ramas de investigación

**26 de noviembre de 2026.** Continúa el [checkpoint 429](429_SPECIALIST_CHECKPOINT.md), que en su versión final ya contiene 429 y 430. Este corte cubre **431–486, 56 identificadores consecutivos**, hasta el commit `2815fd84`. Un identificador puede representar un experimento, un diagnóstico o una auditoría, no necesariamente un entrenamiento. Alcance: investigación de Musashi y dependencias con el plan maestro; no se certifica el estado operativo de los carriles de otros responsables.

**Decisión:** no promover a demo, no reiniciar el SAC monolítico y no abrir otra búsqueda DEAP sobre los mismos años. El candidato más informativo es la **espera en efectivo**: +12,14% compuesto, pero un placebo comparable lo igualó o superó en el 71,67% de los sorteos cuando solo podía empezar en una oportunidad que tampoco se iba a operar. El experimento abierto es **cuándo y cuántas veces esperar sin conocer el presupuesto de pausas del año evaluado**, no volver a optimizar su duración.

## 1. Experimentos y resultados

Retornos en % de cuenta salvo indicación; **pp** = puntos porcentuales, **pb** = puntos básicos. H1/H2 = semestres. Los sondeos por posición pueden solaparse: no sumar sus USD como retorno de cuenta. Las cifras con oráculo usan el futuro solo como referencia. Las comparaciones de 2024 no son una confirmación nueva. Los sorteos, semillas y horizontes no son años independientes. Los ID enlazan los informes, incluidos los subexperimentos que comparten un mismo archivo.

| ID / evidencia | Experimento | Resultado numérico resumido | Decisión o límite |
|---|---|---|---|
| [431](431_GROWING_HISTORY_RETENTION.md) | Historia creciente, cabeza sobre representación congelada | 6 pares; **0/6** superaron el criterio completo (recibo local: `/var/tmp/role431-growing/DONE.json`). | Medía retención, no la imponía. |
| [432–433](431_GROWING_HISTORY_RETENTION.md) | Pisos de retención y reparación de pesos; auditoría de reparaciones | 432: 12/32 híbridos admisibles, 2 adoptados; H2 2023/7 pasó de −2,08% a −2,28%. 433: **0/12** superaron al mejor admisible previo; mediana −0,173 pb. | Reparación local no equivale a beneficio. |
| [434](431_GROWING_HISTORY_RETENTION.md) | Elegir checkpoint por ventaja en vez de MSE | Cambió 15/18 elecciones; mejoró retorno final en 2/6; **0/6** calificaron. | No cambiar el monitor por ese resultado. |
| [435–436](431_GROWING_HISTORY_RETENTION.md) | Señal dentro de semana; quitar filtro de valor esperado | Lineal/no lineal superaron azar en 5/6, pero ventaja absoluta positiva en 0/6. Retornos medianos −7,95/−8,91%; sin filtro −8,13/−8,91%. | El filtro no explica la pérdida por sí solo. |
| [437–439](431_GROWING_HISTORY_RETENTION.md) | Atribución SELL; cierre gestionado vs barreras; órdenes desplazadas | 437: ventaja H2 2022/23 −3,38/+1,70 pb. 438: 0/12 cuentas positivas. 439: en H2 2022, las órdenes exclusivas del cierre gestionado aportaron −5,05/−4,20/−3,51 pp según semilla. | Separar calidad del cierre y coste de reapertura. |
| [440–442](431_GROWING_HISTORY_RETENTION.md) | Vetar próxima entrada, veto con posición virtual y placebo de actividad | 440/441: 0/12 cuentas positivas. Frente a la mediana del placebo 442 ganaron en 3/6 y 2/6 celdas. | No adoptar ninguno de los dos vetos. |
| [443–446](431_GROWING_HISTORY_RETENTION.md) | Refit semanal, atribución a etiquetas/entradas, transferencia semanal y conmutación | 443: 0/6 retornos semanales H2 positivos. 444: cambio del decil +1,32/−1,01 pb (2022/23). 445: +11,30/+5,63 pb en bloque recién visto, +0,89/−0,07 en el siguiente. 446: conmutador 0/6 cuentas positivas. | Una actualización reciente no garantiza mejora posterior. |
| [447](431_GROWING_HISTORY_RETENTION.md) | Segmentos disjuntos, solo cabeza; monitor de validación vs mixto | Retrocesos en bloques anteriores: 12 → 7; peor −4,49 → −2,13 pb. 42 etapas por paciencia, 179–253 épocas; 0/6 cuentas mixtas positivas. | Retiene más, sin demostrar convergencia del modelo completo. |
| [448–449](448_FULL_TEMPORAL_SEGMENTS.md) | Red temporal completa sobre 8 semestres; cruce de pesos y tabla | 448: 18.899 ventanas TRAIN, 4.899 VAL; 0/6 finales positivos **y** activos. 449: mismos pesos, distinta tabla, +2,10%/99 ventas → −3,92%/209. | El checkpoint funcional incluye la tabla, no solo los pesos. |
| [450–452](448_FULL_TEMPORAL_SEGMENTS.md) | Heredar política completa; piso de actividad; replicar cruces | 450: 6 finales positivos, 0 con >2 ventas/semana. 451: +1,0412%/127 ventas vs padre +1,0245%/313. 452: 28 diagonales exactas; en 19 y 43 ninguna época posterior a cero fue positiva y activa. | No confundir una mejora de 0,0167 pp con reproducibilidad. |
| [453–455](448_FULL_TEMPORAL_SEGMENTS.md) | Tabla cruzada; CLOSE/HOLD a igual fill; repetir en campeones compatibles | 453: cruce pasó de 13 a 676 ventas, neto −2.073 USD en las 676. 454: 559 cierres, delta pareado −1.607 USD; en cuenta −20,73% CLOSE vs −2,10% HOLD. 455: en parejas compatibles CLOSE ganó por cuenta en 11/13 rutas distintas. | No modificar el cerrador por un cruce incompatible. |
| [456](448_FULL_TEMPORAL_SEGMENTS.md) / [457](457_ONE_TICK_AND_META_AUDIT.md) | Veto de cierre por semestre, espera de un tick y auditoría de pesos/receta | 456: −295,12 USD pareados, mejoró 3/7 cuentas. 457 tick/tick: −97,14 USD, 4/7. El cambio conjunto de pesos alteró 40/1.104 admisiones; dropout efectivo 0, WD 0,001 en 448–451. | Mantener control CLOSE; no atribuir esas corridas a la receta regularizada. |
| [458](458_FULL_TRAIN_PLATEAU.md), [resultado en 476](476_restart/README.md) | 4 años completos por época; encoder nuevo/transferido × restauración simple/doble | Transferencia exacta en 18.899 × 208 salidas; 12/12 por paciencia (179–245 épocas). Transferido/simple: +2,06/−2,10/−3,49%; aleatorio/simple: +0,07/−0,79/+3,45%. | No promover transferencia ni bifurcación general. |
| [459](459_SEASONAL_PRICE_BRIDGE.md) / [460](460_SEASONAL_ORACLE_STRATEGY.md) | MAE del estacional vs precio; signo del oráculo | 459: 16/16 MAE estacionales mejores que persistencia, **0/16** mejoras de precio con puente directo. 460: acuerdo de signo ideal estacional/precio 83,65% a 1 h, 56,41% a 48 h. | Una predicción del componente no es una cotización ejecutable. |
| [461](461_SEASONAL_ACCOUNT.md) / [462](462_SEASONAL_EXECUTION_COSTS.md) | Estrategia ideal, sin costes / con perfil de costes | Puente 6/24/48 h con SL y pivote: 2023/24 +153,89/+84,08% sin costes; +78,10/+15,12% con costes. Solo anticipar SL con costes: +98,30/+30,61%. | Techo con oráculo; spread y costes configurados, no fills de broker. |
| [463](463_noise/README.md) | Ruido gaussiano corto × largo y señales reales | Cruce conjunto por cero relativo al MAE naive: 1,299 en 2023 y 0,711 en 2024. En 2024 con ambos grupos reales: afinado −20,64%, congelado −25,83%. | Un único umbral MAE no describe el comportamiento real. |
| [464](464_deap/README.md) | DEAP sobre oráculo (4 TRAIN + 1 VAL, población 20, mínimo 200 generaciones) | Con costes, control → DEAP en 2023: +98,30 → +151,27%; en 2024: +30,61 → +41,35%, 235 órdenes. | No es un resultado del predictor. |
| [465](465_accuracy/README.md) / [466](466_early_margin/README.md) | Refinar acierto; margen de anticipación del SL | 465: 56,77% aciertos vs 56,04% en VAL pero retorno +99,73 vs +151,27%. 466: +0,15 ATR elevó aciertos 116/207 → 123/215; retorno +151,27 → +149,09%. | No sustituir al campeón; conservar margen cero. |
| [467](467_forward_gate/README.md) / [468](468_weekly_audit/README.md) | Predictor real con política sellada; actualización semanal | 467: afinado −9,24% con costes, +27,32% sin ellos; congelado −17,37% con costes. 468: fijo/semanal −9,2390/−9,2327%, mismas 415 aperturas. | No pasar a demo ni asumir que el refit semanal lo corrige. |
| [469](469_price_calibration/README.md) / [470](470_barrier_edges/README.md) | Calibración a precio; dirección y hora frente a controles | 469: directo −19,12%/420 órdenes; dos calibraciones 0%/**0 órdenes**. 470: 2.589 propuestas, neto medio −4,09 USD vs −11,76 espejo y −2,37 a otras horas. | Abstención y mejor dirección relativa no implican ventaja neta. |
| [471](471_net_selector/README.md) / [472](472_sell_clock/README.md) | Selector de utilidad neta y DEAP; reloj SELL 48 h | Contexto DEAP H1/H2 2023 −1,70/+12,77%; estacional −6,17/−10,61%. H2: reloj por permutación +14,16% mediano, reloj aprendido +10,57%; selector 28 SELL/29. | No atribuir la ganancia H2 a las señales estacionales. |
| [473](473_exit_value/README.md) / [474](474_close_advantage/README.md) / [475](475_continuation/README.md) | Cierre por regla, ventaja supervisada y valor de continuar | H2 2023, mismas 29 posiciones: HOLD +12,77%; SL/pivote +0,87%; ridge estacional pasivo −7,66%; con continuación +3,63%. Este último redujo cierres en primer tick de 21 a 1, pero perdió 913,70 USD vs HOLD. | Diagnóstico con entradas/unidades fijas, sin reciclaje de capital. Conservar HOLD como control. |
| [476](476_restart/README.md) | Recuperación y auditoría causal | 12/12 finales 458 verificados. 22.989.863 valores de ventana idénticos; truncación/perturbación en 10 wavelet, 2 SSA y 3 Hilbert en 4 cortes. Escalador y 5 canales aprendidos tenían ajuste 2020–23. | No extrapolar esos ajustes hacia 2016–19 como si ya existieran. |
| [477](477_chronological/README.md) / [478](478_direction/README.md) | Predictores cronológicos desde cero; intensidad, espejo y ocupación | 477: 8 redes, 179 épocas; MAE mejora 32/32 (1,64–27,92%). Cuenta estacional 2020–23: −0,78/−8,71/−9,95/+27,56%. 478: 2022 contexto propuso 50 BUY, ejecutó 0; Q4 SELL 24 h +21,53 pb, intervalo [−17,97,+67,51]. | 42 meses de gradiente + 6 de monitor por ventana de 4 años; MAE ≠ PnL. |
| [479](479_gross_cost/README.md) / [480](480_paired_margins/README.md) | Separar coste de dirección; atribuir margen BUY−SELL | 479: estacional 2022 original 4 BUY/200 SELL; bruto menos coste 2/135. 480: a 24 h, contexto estima −102,22 USD de margen frente a −2,59 reales; términos de volatilidad explican −95,92 USD del desplazamiento medio. | No eran solo costes ni falta de compras rentables. |
| [481](481_volatility_direction/README.md) / [482](482_net_gate/README.md) | Quitar volatilidad solo en dirección; aprobadas/rechazadas | 481: en 2022 a 24 h reconoce 221 → 971 de 1.699 BUY superiores rentables; retorno −1,03 → −2,50%. 482: 133 BUY rechazadas con ranura libre +60,23 USD de media; 7 aprobadas libres −135,75 USD a tamaño común. | Oportunidades solapadas, no ganancias acumulables. |
| [483](483_fixed_gate/README.md) / [484](484_side_gates/README.md) | Cuenta con volumen fijo: quitar filtro por separado en BUY/SELL | 483: en 2022 −6,33 → +12,20% sin filtro; DD 29,15 → 32,39%. 484: solo BUY reprodujo ese cambio; 33 nuevas BUY aportaron −4,48 puntos log y desplazar 40 órdenes aportó +22,36. En 2021 solo BUY dio −27,15% vs −11,87%. | El beneficio era desplazar otras operaciones, no comprar mejor. |
| [485](485_cash_wait/README.md) | Espera causal en efectivo ante BUY rechazada | 2020–23 compuesto: disponible −17,96%, comprar −15,56%, esperar **+12,14%**. Esperar en 2021/22 dio −21,42/+18,59%. | Resultado del selector estacional sin volatilidad direccional, no de todas las variantes. |
| [486](486_placebo/README.md) | Sorteo de pausas por semana/franja, exposición comparable | 131.072 cuentas anuales simuladas. Medianas compuestas +6,80% (origen libre) y +14,56% (solo sin orden). Igualaron/superaron la regla el 27,62% y 71,67%; con mismo día, 38,33% y 55,15%. | Los controles conocen el presupuesto semanal observado. No son políticas prospectivas ni 131.072 mercados. |

## 2. Cola del maestro y sus ramas

Actualización 2026-11-28: [496, inventario y control prospectivo](496_prospective_pause/README.md)
ejecuta el replay de archivo de 2/4 y reconstruye las 61 entradas del
inventario 1 para 2025. La disponibilidad histórica de las excepciones
del calendario y el fold de inferencia 3 deben verificarse antes de 5.

Actualización posterior: [497](497_forward_pause/README.md) completó 3–5.
En 2025 pausa −25,64 %, disponible −26,29 %, los 1.024 controles no
pausaron. El criterio relativo remite a auditoría (6), no a promoción;
no se autoriza demo ni nueva optimización sobre ese año.

[498: auditoría cerrada](498_forward_audit/README.md). Ejecución y criterio
relativo reproducidos. Ventaja económica no demostrada: dos pausas, cero
intervenciones posibles del control aleatorio y pérdida neta del 25,64 %.
No activar la tarea 7 ni el floating con este evaluador.

[499: aperturas anteriores a 2025](499_opening_audit/README.md). En 537
entradas sin pausa, el neto previsto/realizado a capital fijo fue
+77,87/−2,06 USD. BUY 48 h ya pierde en bruto. El siguiente diagnóstico
es localizar en qué etapa del selector aparece ese optimismo; no ajustar
un veto o subir el umbral a partir del retrospectivo.

[500: diagnóstico por etapa completado](500_selector_stages/README.md).
En 17.987 instantes la brecha media pasa de −0,03 a +25,54 USD al elegir
lado y a +50,23 al elegir escala. En las 537 aperturas reproducidas es
+79,94 USD. No se modificaron el actor, la ventana ni las reglas.

[501: favorito contra segundo horizonte](501_horizon_pair/README.md).
Manteniendo hora y lado en 537 aperturas: 175 victorias, 214 derrotas y
148 empates al cierre obligatorio. Margen previsto +23,47 USD frente a
−11,15 realizados. No se promueve un cambio de horizonte.

**Decisión tras 501: línea de recalibración cerrada.** No ajustar márgenes,
umbrales, selección de horizonte ni pausas con estos resultados. La
recalibración semanal del cerrador (495) sigue cerrada por separado. Los
pasos 1–6 se ejecutaron para esta hipótesis y no habilitaron 7, 9 ni 10.
Siguiente trabajo de la rama 8: [502, validación de la etiqueta del abridor](502_open_target/README.md),
sin modificar ningún actor ni usar 2025.

[503: especialistas BUY y SELL entrenados con ambas etiquetas](503_open_label_contrast/README.md).
En las mismas 39 semanas de 2023, neto local y ventaja de cuenta produjeron
−3,30 y −4,11 USD por decisión frente a esperar. Frente a igual actividad:
+0,25 y −0,40 USD, con ambos intervalos incluyendo cero. Ninguno pasa a
prueba de cuenta secuencial, floating ni DEAP.

[504: ensayo de cartera de cuatro pares](504_portfolio_veto/README.md).
Herramienta offline de la rama 13, no promoción de 503: sincronización H1
y arbitraje A/B/control de exposición verificados. Falta la cinta económica
común de los cuatro activos; no hay retorno de cartera validado.

[505: compatibilidad de los pronósticos](505_horizon_contract/README.md).
Libro EURUSD 467 reproducido; el contrato original no admite H6 solo. La
variante explícita H6 dio neto negativo en cuatro años con los modelos 477.
Option 3 sólo ofrece 22 orígenes H48 en el monitor por par (mínimo 200).

[506: señal H6 contra precio bid/ask](506_h6_price/README.md). Con las cuatro
redes congeladas y los relojes reconciliados, el brazo de todas las señales
pierde tras costes en los cuatro pares. Señales fuertes: EURUSD +1,52 y
USDCHF +3,51 pb por oportunidad tomada, ambos intervalos incluyen cero;
NZDUSD y USDJPY negativos. No habilita asignación dinámica ni demo.

[507: disponibilidad de las entradas Option 3](507_prefix/README.md).
3.559.556 valores reproducidos exactamente. Corrección espectral causal
verificada en 28.908 valores. La máscara anterior al escalado usó el reloj
nominal: 97/1.078 orígenes por par fuera de la sesión corregida. Reconciliar
la historia antes de generar las propuestas comunes para comparar presupuestos.

[508: reconstrucción corregida de Option 3](508_corrected_clock/README.md).
Reloj verificado por épocas históricas; tres paquetes de desarrollo nuevos,
46.817 ejemplos H6 válidos, sin evaluar 2024. Clasificar por linaje la
entrega de Retsu antes de compararla con una reselección/refit v2.

[509: reselección, refit y ejecución H6 propios](509_refit/README.md).
Tres campeones v2 restaurados; mejora de MAE vs persistencia de 12,14 %
en USDCHF, 0,98 % en USDJPY y 11,22 % en NZDUSD. En el libro de una
posición por par las señales fuertes pierden en los tres. Conservar pesos
para diagnosticar errores de decisión, sin habilitar cartera dinámica.

**510, atribución H6 terminada:** [informe y datos por operación agregados](510_attribution/README.md).
En señales fuertes, NZDUSD y USDJPY ganan antes de costes, USDCHF pierde ya en bruto.
En 40 de 60 errores de dirección del precio se acertó la dirección estacional.
No cambiar los pesos de cartera a partir de este diagnóstico.

**511, [objetivo estacional vs. ejecutable H6](511_paired/README.md):** seis cabezas emparejadas sobre las mismas ventanas. USDJPY fuerte +3,71 pb/orden, frente a +3,05 vendiendo siempre en esas mismas aperturas; NZDUSD y USDCHF negativos. Sin ventaja semanal concluyente ni promoción al portafolio.

**512, [ventas USDJPY contra calendarios de igual exposición](512_timing/README.md):** 195 ventas históricas, diferencia −0,26 pb/venta frente al reloj semanal y +0,04 al igualar frecuencia por cuatro semanas. En las 52 ventas originales, +3,97 netos frente a +5,94 del reloj semanal. No promover la señal por timing.

**513, [ranking bruto de oportunidades SELL](513_rank/README.md):** 4.766 orígenes históricos comparables. Ventaja predicha alto−bajo +19,27 pb; realizada −2,33 pb, concordancia 48,13 %. Con ranura libre, −3,24 pb. No priorizar aperturas con este score ni invertirlo.

**514, [ranking en ajuste vs. cronológico](514_fit_rank/README.md):** las siete cabezas separan en TRAIN (+5,86 a +10,00 pb), solo dos mantienen diferencial positivo en el semestre siguiente. En seis de seis períodos emparejados por origen, el ranking mejora después de incluir las filas en TRAIN. No confundir separación relativa con ganancia neta.

**515, [nulo semanal del ranking SELL](515_week_null/README.md):** TRAIN real +7,29 pb vs mediana permutada +7,50 (999 réplicas, p unilateral 0,613); intercambiando todos los pares, +8,06. Mediana real posterior −2,37 pb. El ranking de ajuste no justifica promoción.

**516, [control positivo de señal causal](516_positive/README.md):** a 20 pb la señal latente pasa (7/7, correlación 0,960); return_1 pasa el ranking en 7/7 pero no el mínimo de correlación (0,782 < 0,80). Ningún resultado artificial justifica promover el SELL real.

**517, [acceso directo a return_1](517_direct/README.md):** corrige la fidelidad artificial (0,782 → 0,958), pero en el ranking real solo cambia +0,20 pb [−0,27; +0,71] y el diferencial queda negativo. No promover ni modificar exposición.

**518, [historial completo vs. encoder](518_upstream/README.md):** la ventana directa mejora +5,05 pb y PCA208 +5,77 pb frente al encoder en ranking real; ambos positivos en 6/7 semestres pero sus mejores ventas rinden −3,08 y −2,78 pb netos. Conservar como controles de representación, sin promoción.

**519, [costes sobre los mismos extremos de 518](519_costs/README.md):** el encoder pierde ya en bruto (−1,82 pb). Ventana y PCA conservan +0,92 y +1,22 pb tras spread/conversión; la comisión simulada de 4 pb supera ambos márgenes. Los intervalos del bruto incluyen cero. Sin promoción.

**520, [sensibilidad USDJPY al contrato de ejecución](520_broker_cost/README.md):** con spread FXCM fijo y tarifa Core publicada (0,80 pb por ida y vuelta), ventana y PCA pasan a +0,12 y +0,42 pb; ambos intervalos incluyen cero. El puente no acredita costes efectivos USDJPY de la demo. Verificación de cuenta delegada en el documento para Retsu; no promover.

**521, [replay de ventas cronológico](521_chrono/README.md):** un score ausente por elegibilidad dependiente de la salida impide puntuar el primario. Variante con margen horario fijado antes del P&L: 4.411 orígenes completos, PCA208 −0,83 pb/venta (310 ventas), ventana −0,14 (311); ninguno supera NOP o el percentil 95 del reloj. Cerrar esta regla; no promover.

**522, [archivo de decisiones independiente de la ejecución](522_decision_archive/README.md):** 31.828 señales para 7.957 orígenes, incluidos los cuatro scores ausentes del testigo de julio de 2021. Los 19.336 scores ya conocidos se reprodujeron; los precios faltantes y salidas tardías quedan en otro registro. Sin P&L nuevo ni reapertura del SELL H6.

**523, [paridad del encoder de selección al compactar](523_encoder_export/README.md):** con cabeza fija, MAE 2019-H2 0,106077 en el padre enmascarado frente a 0,148628 inicializando de nuevo con la misma semilla; el export de 66 entradas recupera 0,106077. Pesos guardados y verificados en 2.184 ventanas. No sustituir en evaluaciones anteriores ni atribuir rentabilidad a esta corrección.

**524, [refit de la cabeza con encoder idéntico](524_head_seeds/README.md):** 5/5 inicializaciones mejoran ambos controles en ambos cortes; MAE medio 0,100089 en monitor y 0,104703 en H2. Campeones en épocas 372–426, réplica 123 exacta. No es un test nuevo ni P&L; siguiente factor aislable: el orden de lotes.

**525, [orden de lotes con inicialización fija](525_batch_order/README.md):** 5/5 órdenes nuevos superan persistencia y cabeza 523 en ambos cortes; MAE H2 0,104756 ± 0,000213. Campeones en cinco épocas distintas (341–445), control 524 y réplica nueva exactos. Siguiente contraste: cabezas congeladas en un tramo posterior, no otro barrido de semillas.

**526, [transferencia congelada a 2020-H1](526_frozen_forward/README.md):** 5/5 superan ambos controles en 1.080 orígenes USDJPY H6. MAE medio 0,145426 vs 0,154618 persistencia y 0,150020 cabeza 523. Preservadas 156 señales sin etiqueta H6. Siguiente control de fase 2: estabilidad pareada de la ablación en desarrollo, sin seleccionar con 2020-H1.

**527, [ablación pareada de technical.return_1](527_paired_ablation/README.md):** 5/5 empeoran sin el canal en selección 2019-H2 (+0,000028 MAE), 5/5 mejoran en monitor H1 (−0,000147); ambos IC semanales incluyen cero. Máscara vacía exacta. Mantener las 66 entradas; probar interacción con su log-retorno antes de interpretar redundancia.

**528, [factorial retorno simple × log-retorno](528_return_pair/README.md):** en H2 quitar ambos da +0,00007957 MAE; interacción +0,00001026, ambos IC semanales incluyen cero. En H1 la retirada conjunta mejora la media. No se acredita sustitución estable; mantener la receta de 66 entradas.

**529, [reajuste emparejado 66 frente a 65](529_paired_refit/README.md):** retirada física del retorno simple con paridad exacta; diez cabezas entrenadas. El monitor favorece a 65 en 5/5, pero en H2 solo 2/5; delta MAE +0,000024158, intervalo semanal cruza cero. Conservar 66 y cerrar este contraste sin evaluar 2020.

**530, [avance temporal congelado, 2020-S2](530_forward_h2/README.md):** las cinco cabezas de 66 entradas superan a persistencia y a 523 en 1.149 filas. El ahorro medio frente a persistencia baja de 5,95 % a 0,98 %, con IC semanal del ahorro absoluto que incluye cero. Sin refit, selección de semilla ni P&L. Siguiente diagnóstico: descomponer el error de dirección y amplitud con predicciones archivadas.

**531, [dirección y magnitud separadas](531_sign_size/README.md):** quitar retorno simple en 2019-S2 mejora magnitud (−0,00020135) pero aumenta penalización de signo (+0,00022551). Con 66 entradas, el continuo supera al mismo signo con mejor constante TRAIN en cinco cabezas en ambos semestres de 2020. Conservar salida continua y 66 como referencia. El diagnóstico no sustituye al contraste de aprendizaje de extremo a extremo.

**532, [contraste de extremo a extremo 65/66](532_paired_e2e/README.md):** diez entrenamientos y recarga de diez campeones. En 2021-S1 el MAE de 65 menos 66 es +0,000283 [0,000113; 0,000469], margen +0,0001. Mantener 66. 4/5 de cada brazo baten a persistencia; no es calificación de trading. Próximo control: comparar el procedimiento congelado de 525 en las mismas filas.

**533, [congelado 525 frente a completo 532](533_frozen_vs_e2e/README.md):** mismos 1.084 orígenes en 2021-S1. MAE 0,099046 vs 0,100478; delta completo menos congelado +0,001432 [−0,002363; +0,006132]. 5/5 vs 4/5 superan persistencia. Mantener referencia congelada; no es una ablación pura del gradiente.

**534, [actualización del encoder con inicios idénticos](534_matched_encoder/README.md):** cinco pares de 66 entradas. Completo menos fijo: delta MAE +0,000170 [−0,004015; +0,005100]. Menor error de magnitud (−0,004590) compensado por mayor coste de signo (+0,004760), pese a más signos correctos. Mantener referencia congelada.

**Entrega externa, no réplica de 509:** [EURUSD Opción 4 de Retsu](https://github.com/harveybc/predictor/blob/eeeef704/docs/handoffs/RETSU_PHASE1_MASTER_CHECKPOINT_2026_11_22.md).
Los ocho JSON finales (cuatro trabajos, dos splits) muestran que el incremento de tendencia supera a su persistencia en 10/10 horizontes de H2 2023 y 10/10 de 2024. La suma de incrementos pronosticados de tendencia y estacionalidad supera a la persistencia de esa misma suma sólo en 1/10 en H2 2023 (48 h) y en 0/10 en 2024. A 6 h el exceso de MAE de la suma en 2024 es 0,225 pips; no es pérdida por operación. No es el dataset v2 de los tres cruces, ni precio ejecutable, ni un libro con costes. No promover la suma a señal de apertura o peso de cartera; el contraste propio posterior a 509 sigue separado.

**Orden operativo propuesto, no trabajos lanzados.** Primero 1 y 2 en paralelo; después 3 y 4 cuando tengan sus insumos; 5 → 6 → 7 son barreras comunes. Las líneas 8–13 son condicionales o delegadas, no motivos para ocupar GPU repitiendo una búsqueda rechazada. Gamma: 5090 y 5070 Ti; Omega: CPU y 4070. No contar con Dragon para este carril.

| N | Rama / tarea | Entregable o criterio verificable | Requiere | Dónde / qué puede ir en paralelo |
|---:|---|---|---|---|
| 1 | Datos: inventariar tramo posterior y su historia previa | Manifiesto EURUSD H1, 61 columnas en orden, OHLC, cobertura, timestamps de publicación, costes y corte de etiquetas. Distinguir período posterior a 2023 de período realmente no usado (2024 ya se examinó). Si falta serie real, no sustituirla. | Ninguna | Omega CPU; en paralelo con 2 y documentación de 8. |
| 2 | Mini-plan de pausa prospectiva: congelar reglas antes de leer resultados nuevos | Tres políticas: disponible, azar y BUY. Estimar frecuencia/duración solo con pasado maduro; sin usar número de pausas, exposición final ni PnL de la semana evaluada. Fijar semillas, estratos, actualización, tamaño, costes, métricas y regla de decisión; probar sobre archivos 485/486. | Ninguna | Gamma/Omega CPU; pruebas de calendario, ausencia de futuro y contabilidad separables; con 1. |
| 3 | Productores y predictor punto-en-el-tiempo | Reconstruir scaler, Kalman/GMM y ventanas por corte; paridad al truncar fuentes, incluido calendario; congelar linaje e inferencia antes del replay. Usar políticas comparables sobre las mismas predicciones; entrenar solo si el protocolo lo exige. | 1; contrato de fechas de 2 | CPU por productor/corte; si se requiere ajuste, corto/largo en las dos GPU de Gamma; Omega 4070 para réplica necesaria, no duplicado. Con 4. |
| 4 | Control aleatorio desplegable y simulador | Replay con una posición, reloj UTC, SL/TP y costes comunes; bloquear solo si libre; probar que cambiar PnL/salida futura no cambia disparo ni duración; los tres brazos deben coincidir con pausa cero. | 2 | Omega/Gamma CPU; implementación y tests con 3. |
| 5 | Comparación cronológica nueva | Registrar retorno, DD realizado y exposición, actividad/lado, semanas sin operar, aperturas desplazadas y sensibilidad entre semillas. Publicar también nulo o negativo; no escoger semilla por PnL. | 1–4 y período admisible | CPU de Gamma y Omega por semilla/corte independiente; **dentro** de una cuenta, cronología secuencial. |
| 6 | Auditoría independiente y dictamen | Reproducir entradas/libros, contrastar contra azar y disponible, comprobar ventaja neta y coste de riesgo en los criterios sellados. Si no pasa, cerrar esta hipótesis; si falta historia nueva, observación hacia delante sin promoción. | 5 | CPU para reproducción; auditoría de un bloque acabado puede solaparse con otros. Dictamen al final. |
| 7 | Proveedor y demo/paper, carril delegado | Solo tras calificación: paridad de las entradas reales y pesos con el simulador, frescura horaria, cuenta virtual separada, sombra mínima de 7 días y revisión antes de relevo. | 6 favorable para **este** candidato; preparar inventario sin desplegarlo sí es independiente | Responsable del proveedor/paper (Retsu en la integración); no tocar servicios ni reasignar Dragon desde este plan. |
| 8 | Especialistas OPEN/CLOSE y reproducibilidad | En pausa: para reabrir, hipótesis nueva, referencia y etiquetas alineadas; probar abridor contra azar/NOP con actividad y PnL neto, cierres a igual posición contra HOLD/reloj. Integrar BUY/SELL/cierres solo si cada parte pasa; 458 ya terminó. | Hipótesis distinta y protocolo explícito, no repetir 429–458 o 473–475 | Preparar diseño en CPU en paralelo; entrenamiento por semilla en Gamma/Omega solo al reactivar. |
| 9 | Fase 2: floating y pesos | 351 cerró **solo** el vecindario congelado de 71 entradas/28 grupos (111 vecinos; 49 ausencias de fase 2 candidatas a volver). Las 61 de 477 son otra receta. Reabrir con evaluador reproducible cambiado; ida y vuelta acumulativa, exportar pesos/tabla y verificar paridad tras compactar. | 6 u 8 produce evaluador calificado para la rama; no usar automáticamente el de otra tarea | Decisiones del floating en secuencia; controles de paridad, pesos y semillas independientes en CPU/GPU. |
| 10 | Búsqueda de arquitectura/entrenamiento y análisis de genes | Después de 9: refit reproducible; verificar extremo/interior de cada gen en el módulo real, registrar genotipo, fenotipo, semilla, curvas y métricas por candidato; luego DEAP. Distinguirlo del DEAP de **estrategia** ya hecho en 464/465/471. | 9 y puerta de reproducibilidad; no iniciar por un único campeón | Evaluación de candidatos/semillas distribuible; selección entre generaciones secuencial. |
| 11 | Generalización, historia y sintéticos | Rama de reserva: preferir historia real coherente. Si se reactiva generación, calificar conjuntamente precio/entradas por régimen, controles económicos y 4 real vs 4+4 en iguales columnas y validación. STL **de entradas** sigue en pausa; no confundir con STL del **target** de 459–486. MMD no es un resultado establecido. | Brecha específica documentada, datos/versiones compatibles y control igual; no es prerrequisito de 5 | Inventario con 1; generador/entrenamiento solo al reactivar y sin competir con 3. |
| 12 | Adaptación temporal y mecanismo multiagente | Refit semanal/replay reciente vs modelo fijo en el mismo tramo nuevo; crédito por oportunidad y Pareto solo si hay expertos accionables. 443 y 468 no justifican actualización automática. | Abridor/estrategia reproducible y un período diferente para evaluar el cambio | Pares fijo/adaptativo en GPU; contabilidad y atribución en CPU. No mezclar con 5. |
| 13 | Largo plazo multiactivo y cartera | Solo después de validar un activo: repetir fases 1/2 por activo con costes y disponibilidad propios; luego asignación/rebalanceo walk-forward y comparación con cartera de referencia antes de paper multiactivo. | 6 favorable, calificación por activo; para cartera, varios activos admitidos | Preparar contratos de datos aparte; por activo en paralelo; asignación y evaluación de cartera después. |

Referencias de alcance: [índice maestro](README.md), [roadmap de plataforma y otras líneas](08_IMPLEMENTATION_ROADMAP.md), [cierre local 351](351_PHASE2_EXIT_AND_ARCHITECTURE_SEARCH.md), [reconciliación 353](353_SELECTION_RESEARCH_RECONCILIATION.md), [especialistas 358](358_ACTION_SPECIALISTS_COMPARISON.md). Las prioridades operativas de plataforma, publicaciones y servicios de terceros conservan sus propios planes: este corte no las declara completadas ni las pone en ejecución.
