# 535. Checkpoint del plan maestro: experimentos 488–534 y cola de trabajo

**3 de diciembre de 2026.** El [checkpoint formal 487](487_MASTER_PLAN_CHECKPOINT.md) cortaba en 486; sus notas posteriores no son nuevos checkpoints. Este corte llega al commit `c722496e`: **47 IDs consecutivos**, una fila y una referencia primaria por ID. Incluye experimentos de entrenamiento, replays, controles negativos/positivos, auditorías y pruebas de datos; no son 47 entrenamientos independientes. No se cuentan como corridas propias las entregas externas de Retsu, ni como entrenamientos nuevos la reutilización de archivos. El corte 535 es documental.

**Decisión vigente:** 66 entradas y encoder congelado como referencia para el pronóstico estacional USDJPY H6. No se acreditó una estrategia de trading para producción ni se habilitó DEAP de arquitectura. El avance más informativo: actualizar el encoder adelanta los campeones y mejora el tamaño estimado, pero el mayor coste de signo compensa esa mejora en el MAE total.

## 1. Todos los trabajos desde el último checkpoint

MAE: error absoluto medio del objetivo indicado, menor es mejor; en USDJPY H6 son unidades de precio del **incremento estacional**, no del precio ejecutable. Pb = puntos básicos; S1/S2 = semestres. Regret = diferencia frente al mejor de los primeros actos contrafactuales, no pérdida realizada. USD por decisión u oportunidad no se suman como retorno. IC descriptivos, no garantías sobre otros períodos o semillas.

| ID / evidencia | Qué se probó | Resultado numérico y lectura |
|---:|---|---|
| [488](488_sac_objective/README.md) | SAC: actor frente al crítico congelado | En 16 estados de monitor, regret medio: actor 7,29 USD, Q mínimo 13,42, objetivo blando retrospectivo 4,38. El gradiente se opuso al neto en 9/12 estados informativos. |
| [489](489_FROZEN_CRITIC_FACTORIAL.md) | Crítico: mercado/posición × continuación blanda/greedy | 2.821 estados, 42.315 continuaciones. Actor: 20,57 USD de regret; Q original añadió 3,24 USD. Los 48 deltas brazo/semilla/trimestre fueron peores que el actor. |
| [490](490_ROLE_SIGNAL_TRANSFER.md) | Transferencia por rol y control de señal plantada | Acierto ajuste→2023: sin posición 94,1→27,1 %, largo 93,1→71,0 %, corto 95,9→47,3 %. Control plantado ≥99,8 %. En 39 semanas independientes de 10.000 USD: 131 trades del actor, neto medio −0,62 USD/semana. |
| [491](491_MATCHED_ROLE_RECENCY.md) | Datos recientes frente a antiguos, a igual cobertura | 102 bosques; los 9 IC estimables con presupuesto completo incluyen cero. Cerrar corto con datos recientes frente al actor: +12,81 USD/decisión en 2023-S1 y −6,10 en S2. |
| [492](492_FIXED_VINTAGE.md) | Años de ajuste fijos, mismos modelos en ambos semestres | 12 checkpoints. Ajustar con 2022 en vez de 2021: apertura +2,84→−2,22 USD/decisión; cierre corto +6,15→−1,64. Cambiar la ventana de entrenamiento no era necesario para que se invirtiera el resultado. |
| [493](493_disagreement/README.md) | Atribución de desacuerdos entre modelos | En corto, pasar de HOLD a CLOSE aportó +6,71 USD/decisión en S1 y −3,52 en S2; la transición inversa −0,56 y +1,87. No son retornos acumulables. |
| [494](494_shadow_gate/README.md) | Vetar desacuerdos antes de actuar | Cierre corto: 0 vetos en 137 recomendaciones, 87 perjudiciales. En apertura: 114 vetos/187; +2,20 USD/decisión vs nunca vetar, −1,14 vs vetar siempre. |
| [495](495_weekly_calibration/README.md) | Recalibración semanal del cierre corto | Sesgo con margen +31,25→+7,16 USD, pero AUC 0,651→0,314. Margen solo / con posición: −2,72 / −2,83 USD por decisión vs actor. Cerrada. |
| [496](496_prospective_pause/README.md) | Esperar en efectivo frente a pausas aleatorias causales | 2020–23 compuesto: disponible −17,96 %, pausa +12,14 %, mediana aleatoria +6,49 %. 372/1.024 controles igualaron o superaron la pausa. Se reconstruyeron 61 columnas para 2025. |
| [497](497_forward_pause/README.md) | Pausa con reglas congeladas, EURUSD 2025 | Sobre 10.000 USD: disponible −26,29 % (105 trades); pausa −25,64 % (104, dos pausas). DD realizado 33,49 % y 32,91 %. Los 1.024 controles no pausaron. |
| [498](498_forward_audit/README.md) | Auditoría independiente del replay 497, interna al proyecto | 105 y 104 operaciones reproducidas, error de saldo ≤4,92×10⁻¹¹ USD. La señal perdió 2.564,36 USD; el control no tuvo intervenciones. Sin promoción. |
| [499](499_opening_audit/README.md) | Aperturas anteriores a 2025 | 537 entradas sin pausa: a capital fijo, neto previsto +77,87 USD frente a −2,06 USD realizado. BUY 48 h ya perdía antes de costes. |
| [500](500_selector_stages/README.md) | Sesgo introducido al elegir lado y horizonte | 17.987 instantes: brecha prevista−real −0,03→+25,54→+50,23 USD al seleccionar lado y escala; +79,94 USD en las 537 aperturas. |
| [501](501_horizon_pair/README.md) | Horizonte favorito contra segundo, misma hora/lado | 175 victorias, 214 derrotas, 148 empates. Margen previsto +23,47 USD vs −11,15 realizado. Cierre de la línea de recalibración. |
| [502](502_open_target/README.md) | Etiqueta del abridor: neto local vs ventaja sobre NOP | 1.788 estados, 5.364 liquidaciones. En 2023, signos opuestos en 12/349 BUY y 9/349 SELL. Incluso el oráculo del neto local eligió una acción inferior para la cuenta en 16/349 estados. |
| [503](503_open_label_contrast/README.md) | Especialistas BUY/SELL: aprender las dos etiquetas | 39 semanas de 2023: neto local / ventaja de cuenta rindieron −3,30 / −4,11 USD por decisión vs esperar; +0,25 / −0,40 vs igual actividad, ambos IC incluyen cero. |
| [504](504_portfolio_veto/README.md) | Arbitraje de cartera A/B, cuatro pares | 6.199 horas comunes; en 51 pruebas simultáneas con propuestas de control, sin veto / con veto admitieron 204 / 102 órdenes. Verifica asignación, no retorno de cartera. |
| [505](505_horizon_contract/README.md) | Compatibilidad entre pronósticos H6 y estrategia multihorizonte | Se reprodujeron 415 trades EURUSD, retorno −9,239 %. La estrategia original con solo H6 abrió 0 veces en 3.627 orígenes. Option 3: 22 orígenes H48 en monitor por par, mínimo 200. |
| [506](506_h6_price/README.md) | Señal estacional H6 contra bid/ask real histórico | Todas las señales: 4/4 pares perdieron tras costes. Señales fuertes: EURUSD +1,52 y USDCHF +3,51 pb/oportunidad, ambos IC incluyen cero; NZDUSD y USDJPY negativos. |
| [507](507_prefix/README.md) | Auditoría causal de entradas y reloj | 3.559.556 valores reproducidos; corrección espectral verificada en 28.908. Con el reloj nominal, 97/1.078 orígenes por par quedaban fuera de la sesión correcta. |
| [508](508_corrected_clock/README.md) | Reconstrucción de datos con reloj corregido | 3 paquetes × 114 entradas candidatas; 46.817 ejemplos H6 válidos: USDCHF 15.618, USDJPY 15.600, NZDUSD 15.599. Regla final verificada en 288 meses/par. |
| [509](509_refit/README.md) | Reselección y refit H6 por activo | USDCHF/USDJPY/NZDUSD: 109/29/109 columnas; mejora MAE vs persistencia 12,14/0,98/11,22 %. Con una sola posición y señal fuerte: −5,86/−3,87/−1,59 pb/trade. |
| [510](510_attribution/README.md) | Separar coste, dirección del precio y del estacional | En 40 de 60 errores de dirección del precio sí se acertó la dirección estacional. En las señales fuertes, NZDUSD y USDJPY ganaban en bruto; USDCHF ya perdía antes de costes. |
| [511](511_paired/README.md) | Objetivo estacional vs ejecutable H6, seis cabezas | USDJPY fuerte +3,71 pb/trade frente a +3,05 vendiendo siempre en esas aperturas. Con objetivo ejecutable fuerte, NZDUSD −2,43 y USDCHF −6,71 pb/trade. |
| [512](512_timing/README.md) | Ventas USDJPY frente a calendarios de exposición comparable | 195 ventas: −0,26 pb/venta frente al reloj semanal y +0,04 igualando frecuencia por cuatro semanas. En las 52 originales: +3,97 vs +5,94 pb del reloj semanal. |
| [513](513_rank/README.md) | Ranking bruto de oportunidades SELL | 4.766 orígenes: diferencial previsto alto−bajo +19,27 pb; realizado −2,33 pb; concordancia 48,13 %. Con ranura libre: −3,24 pb. |
| [514](514_fit_rank/README.md) | Ranking en ajuste vs semestre siguiente | 7/7 cabezas separaron en TRAIN (+5,86 a +10,00 pb); solo 2/7 conservaron diferencial positivo en el semestre siguiente. |
| [515](515_week_null/README.md) | Control por permutación semanal del ranking | TRAIN real +7,29 pb vs mediana permutada +7,50 (999 réplicas, p=0,613). Mediana real posterior −2,37 pb. |
| [516](516_positive/README.md) | Control positivo: señal causal plantada | Con 20 pb, señal latente: 7/7 rankings positivos, correlación 0,960. Señal en return_1: 7/7, pero correlación 0,782 < mínimo 0,80. No es P&L real. |
| [517](517_direct/README.md) | Acceso directo al retorno simple | Fidelidad al estímulo artificial 0,782→0,958. Mejora de ranking real +0,20 pb, IC [−0,27; +0,71]; diferencial final negativo. |
| [518](518_upstream/README.md) | Ventana completa y PCA208 frente al encoder | Mejoras de ranking +5,05 y +5,77 pb, positivas en 6/7 semestres; las mejores ventas seleccionadas aún rindieron −3,08 y −2,78 pb netos. |
| [519](519_costs/README.md) | Atribución de costes en los extremos del ranking | Encoder: −1,82 pb ya en bruto. Ventana/PCA tras spread y conversión: +0,92/+1,22 pb, por debajo de los 4 pb de comisión simulada. |
| [520](520_broker_cost/README.md) | Sensibilidad al contrato de costes USDJPY | Con comisión Core publicada de 0,80 pb ida y vuelta: ventana +0,12 y PCA +0,42 pb; ambos IC incluyen cero. No equivale a verificar el coste efectivo de demo. |
| [521](521_chrono/README.md) | Replay cronológico de SELL con una sola posición | Primario no puntuable por un score ausente. Variante de margen horario: 4.411 orígenes; PCA −0,83 pb/venta (310), ventana −0,14 (311). Ninguno superó NOP ni P95 del reloj. |
| [522](522_decision_archive/README.md) | Archivo de decisiones independiente de la ejecución | 31.828 señales para 7.957 orígenes; 19.336 puntuaciones previas reproducidas y cuatro ausentes recuperadas. No es otro backtest rentable ni reabre 521. |
| [523](523_encoder_export/README.md) | Compactación: paridad del encoder y sus pesos | 2019-S2: MAE padre con máscara 0,106077; compacto reinicializado 0,148628; exportación con offset 0,106077. Paridad verificada en 2.184 ventanas. |
| [524](524_head_seeds/README.md) | Variar inicialización de cabeza con encoder fijo | 5/5 superaron ambos controles en ambos cortes. MAE medio monitor/S2: 0,100089/0,104703; campeones en épocas 372–426; réplica exacta de semilla 123. |
| [525](525_batch_order/README.md) | Variar orden de lotes, misma inicialización | 5/5 superaron ambos controles. MAE 2019-S2 0,104756 ± 0,000213 (DE entre corridas); campeones 341–445. Controles de repetición exactos. |
| [526](526_frozen_forward/README.md) | Avance congelado USDJPY 2020-S1 | 1.080 orígenes: MAE persistencia 0,154618, cabeza anterior 0,150020, nuevas cabezas 0,145426. 5/5 superaron ambas; mejora vs persistencia 5,95 %. |
| [527](527_paired_ablation/README.md) | Ablación congelada de technical.return_1 | Sin el retorno: en 2019-S2 empeoran 5/5 (+0,000028 MAE); en S1 mejoran 5/5 (−0,000147). Ambos IC semanales incluyen cero. |
| [528](528_return_pair/README.md) | Factorial: retirar retorno simple, log-retorno o ambos | En 2019-S2 quitar ambos: +0,00007957 MAE; interacción +0,00001026. Ambos IC incluyen cero pese a correlación de entradas 0,9999993 en el último lag. |
| [529](529_paired_refit/README.md) | Retirada física y reajuste 65 vs 66 | 10 cabezas; 7.688 representaciones con paridad exacta antes del refit. En S2, 65 gana 2/5; MAE 65−66 = +0,00002416. Mantener 66. |
| [530](530_forward_h2/README.md) | Avance congelado USDJPY 2020-S2 | 1.149 orígenes: MAE congelado 0,116271 vs persistencia 0,117419. 5/5 ganan, pero la mejora cae al 0,98 % y el IC semanal del ahorro incluye cero. |
| [531](531_sign_size/README.md) | Separar dirección/magnitud y probar magnitud fija de TRAIN | 2020-S2: con los mismos signos, MAE magnitud continua 0,116271 vs mejor constante 0,120486. En 2019-S2, quitar retorno mejora magnitud −0,000201 y empeora penalización de signo +0,000226. |
| [532](532_paired_e2e/README.md) | Entrenamiento completo 65 vs 66, cinco pares | En 1.084 orígenes de 2021-S1: MAE 0,100761 vs 0,100478; delta +0,000283, IC [+0,000113; +0,000469], margen +0,000100. 4/5 por brazo vencen persistencia; 9/10 campeones entre épocas 4–20. |
| [533](533_frozen_vs_e2e/README.md) | Congelado histórico 525 vs completo 532 | Mismas 1.084 fechas: MAE 0,099046 vs 0,100478; 5/5 vs 4/5 superan persistencia. Delta completo−congelado +0,001432, IC [−0,002363; +0,006132]. Inicializaciones no emparejadas. |
| [534](534_matched_encoder/README.md) | Congelar vs entrenar el encoder con inicios idénticos | Cinco fijos nuevos y cinco completos de 532 verificados. MAE fijo/completo 0,100307/0,100478; signo correcto 58,49/62,42 %. Delta MAE +0,000170, IC [−0,004015; +0,005100]; contribuciones de magnitud −0,004590 y signo +0,004760. Campeones fijos 75–237; completos 4–20. |

## 2. Cola del plan y paralelismo

Orden y dependencias, **no una lista de jobs en ejecución**. La tarea 1 es la continuación explícita de 534; 2 es la confirmación propuesta si procede. Las demás son ramas del maestro con sus condiciones, no once lanzamientos autorizados a la vez. La hipótesis de pausa de 496–498, la recalibración 495/501 y la regla SELL de 521 no se agendan de nuevo. Recursos de Musashi: Omega y Gamma según disponibilidad; Dragon está reservado al carril delegado.

| N | Rama y prioridad | Qué se medirá / condición de salida | Recurso | Dependencia y paralelismo |
|---:|---|---|---|---|
| 1 | Inmediata: cruzar signo × magnitud de 534 | Cuatro combinaciones por fecha y semilla, mismos 1.084 orígenes. MAE, coste de signo, exceso/defecto de magnitud, controles diagonales e IC semanal. No reajustar pesos ni elegir semilla. | CPU Omega; GPU no necesaria | Sin dependencia nueva. Sí: con 2 (solo diseño), 3 y preparación de 4. |
| 2 | Confirmación temporal del diagnóstico (propuesta condicionada) | Fijar de antemano combinación, referencia y criterio. Si 1 justifica seguir, comparar pesos congelados en otro período admisible; separar MAE de P&L. | CPU Omega o Gamma, por cabeza | Protocolo e inventario en paralelo con 1; puntuar solo después de sellar candidato y período. |
| 3 | Coste y datos de ejecución por activo (delegado) | Recibo de coste efectivo, spread, comisión, financiación, conversión y marcas; no sustituir el coste simulado de 520 por una tarifa supuesta. | CPU/proveedor; Retsu, sin reservar GPU de este carril | Sí, independiente de 1–2. No bloquea el diagnóstico estacional. |
| 4 | Nueva hipótesis que transforme señal en orden rentable | Solo con una hipótesis distinta de SELL H6 o de la pausa descartada: ofertas causales por origen, NOP, reloj a igual exposición, retorno neto, DD y actividad con costes. Auditoría/reproducción del libro antes de calificar. | CPU Omega/Gamma para replay y auditoría; GPU solo si requiere un modelo nuevo | Diseño en paralelo con 1–3. Calificación requiere hipótesis, corte y costes válidos; cada cuenta sigue el tiempo en secuencia. |
| 5 | Especialistas OPEN/CLOSE y reproducibilidad (en reserva) | Abrir vs NOP/azar con actividad comparable; CLOSE vs HOLD/reloj en la misma posición. Integrar expertos solo si pasan individualmente. No relanzar SAC monolítico ni la recalibración 495. | CPU para etiquetas/replay; GPU Gamma/Omega para entrenamientos por semilla | Diseño independiente de 1–3; entrenar únicamente con hipótesis y protocolo nuevos. Puede alimentar 4 o 6. |
| 6 | Fase 2: floating acumulativo y análisis de pesos | Con evaluador calificado para la tarea: ida quitando una entrada/grupo por vez, vuelta con todas las bajas de fase 2 admisibles; exportar pesos, medir paridad y refit. No mezclar las recetas de 71, 61 y 66 entradas. | CPU para máscaras/paridad; GPU para refits | Requiere evaluador reproducible de la rama; para trading, 4 o 5. Decisiones aceptadas en secuencia; controles y semillas en paralelo. |
| 7 | DEAP de arquitectura y entrenamiento; análisis de genes | Después de 6: comprobar genotipo→parámetro efectivo, guardar genes, métricas, semillas, pesos y curvas por candidato. No confundir con DEAP de estrategia ya realizado. | GPU Gamma/Omega por candidato; CPU para validación y análisis | Depende de 6 y refit reproducible. Candidatos paralelos dentro de una generación, generaciones sucesivas. |
| 8 | Historia real y generación sintética (en reserva) | Inventariar cobertura común; solo si se reactiva, comparar 4 reales vs 4 reales + 4 sintéticos, mismas columnas/validación y coherencia precio–entradas por régimen. STL de entradas sigue pausado. | CPU por serie/segmento; GPU para generador y entrenamiento | Inventario paralelo a 1–4. Experimento costoso condicionado a datos, hipótesis y controles; no lanzar por ocupar GPU. |
| 9 | Adaptación semanal y mecanismo multiagente (en reserva) | Fijo vs adaptativo en el mismo tramo posterior; crédito por oportunidad y Pareto solo con expertos operables. No reabrir la corrección de sesgo semanal rechazada. | GPU para refits; CPU para contrafactuales y cuentas | Tras disponer de estrategia/experto reproducible; pares y semillas en paralelo, actualización de una trayectoria en orden temporal. |
| 10 | Cartera y balanceo (largo plazo) | Primero validar un activo; luego fases 1/2 por activo y propuestas netas causales de cuatro controladores. Comparar equiponderación, arbitraje y control de exposición sobre un reloj común. | GPU por activo si requiere entrenamiento; CPU para libro y arbitraje | Contratos e inventario en paralelo con 3–4. Replay económico necesita activos calificados y sus propuestas; no usar el ensayo 504 como P&L. |
| 11 | Proveedor, shadow y demo/paper (delegado; no habilitado) | Paridad de columnas y pesos, datos reales frescos, revisión del libro y al menos 7 días de sombra antes de relevo. El MAE de 534 no autoriza pasar a demo. | CPU/VM del carril delegado; sin GPU de entrenamiento asignada aquí | Preparación técnica en paralelo con 3. Promoción solo tras calificación económica, auditoría y sombra del candidato concreto. |

**Lectura del orden:** comenzar por 1 en CPU. No se necesita GPU para probar los dos cruces recíprocos porque ya existen ambas predicciones. La selección de entradas para pronóstico, la demostración de rentabilidad de una regla y la puesta en demo son decisiones diferentes; el éxito en una no libera automáticamente la siguiente.

**Actualización posterior al corte:** tareas 1 y 2 ejecutadas en [536](536_sign_magnitude_cross/README.md). El híbrido signo completo/magnitud fija pasó exploración en 2021-S1, pero no confirmó ventaja sobre ambos originales en 2021-S2. No se promueve ni se repite en otro semestre para buscar una victoria. La tarea 3 sigue delegada; la siguiente decisión propia es definir la hipótesis distinta y los controles de la tarea 4.

**Tarea 4, primer contraste:** [537](537_consensus_open/README.md) examinó aperturas por unanimidad BUY/SELL en 2022. No superó el reloj de exposición equivalente ni tuvo neto positivo en ambos semestres; regla cerrada. No se libera floating, DEAP ni demo por este resultado.

**Atribución de la misma regla:** [538](538_direction_bridge/README.md) separó signo estacional, dirección del precio, spread y comisión en las mismas 58 aperturas. Solo 25 aciertos de precio antes de costes (control de lado: mediana 29); los costes redujeron los ganadores a 23. No se reabre 537.

**Contraste de objetivo 539:** [dos cabezas sobre el mismo encoder](539_target_pair/README.md), cinco pares y cuatro años de ajuste. En los 58 horarios de 2023 con ventana válida: económica +45,18 USD (3 órdenes), estacional −199,59 (32); IC semanal del delta incluye cero. No califica para demo ni para desbloquear selección económica.

**Estabilidad de 539 en validación:** [540](540_vote_geometry/README.md) encontró 750/1.404 ventanas con BUY y SELL económicos simultáneos y 220 con desacuerdo exclusivamente de umbral. No cambiar la unanimidad; separar variación de encoder y ajuste de cabeza antes de cambiar la estrategia.

**Encoder común:** [541](541_shared_encoder/README.md) reprodujo la cabeza 7 y ajustó las cinco sobre los mismos embeddings. Aún hubo 718/1.404 ventanas con votos activos opuestos (−2,28 puntos frente a 540; IC incluye cero). Siguiente aislamiento: inicialización vs orden de lotes de la cabeza, sin reabrir la política.

**Inicialización frente a lotes:** [542](542_init_order/README.md) aisló 683/1.404 conflictos al cambiar solo el inicio y 0/1.404 al cambiar solo los lotes con inicio 7 (delta +48,65 puntos). Las dos réplicas 7/7 reprodujeron 541. Priorizar arranque de la cabeza; no inferir rentabilidad de votos estables.

**Inicio neutro:** [543](543_neutral_start/README.md) bajó el MAE frente al aleatorio, sin mejora demostrada frente a la constante de TRAIN (delta +0,00000022). Los cinco campeones neutrales cambiaron 256–428 votos respecto a época cero. Conservar el control constante y distinguir capacidad de ajuste de señal transferible; no se habilita trading.

**Referencia lineal determinista:** [544](544_deterministic_lad/README.md) recuperó las dos señales plantadas, pero el óptimo de error absoluto de TRAIN dio MAE 2,253316 en 2022 frente a 1,376454 de la mediana (+63,7 %). No promover. Medir extrapolación del embedding y concentración del error con los pesos ya guardados antes de proponer otro entrenamiento.

**Rango de activaciones:** [545](545_embedding_support/README.md). Las 1.063/1.404 ventanas fuera de al menos un rango principal de TRAIN acumulan el 97,94 % del exceso neto de MAE de 544. Recortar con pesos fijos mejora a 1,9920, peor que la mediana 1,3765. Rastrear el desplazamiento por familia y módulo antes de cambiar el entrenamiento.

**Localización:** [546](546_stage_shift/README.md). En 2022, 1.378/1.404 ventanas ya cruzan un extremo de TRAIN en las entradas, incluidas las 1.063 de 545. SMA/EMA de 200: 1.347 cada una; residuo EMD: 1.346; retorno de un paso: 61. Auditar precio, reloj, escalado y procedencia antes de contrastar nivel frente a representación relativa causal. No se reentrenó ni cambió el conjunto de entradas.

**Reconciliación en origen:** [547](547_price_clock_scale/README.md). Cero diferencias en 6.009.432 valores en el entorno reproducible; reloj bid confirmado en 2.824/2.824 orígenes. Antes del z, SMA/EMA200 ya excedían TRAIN en 1.375 ventanas de 2022. Otro entorno difirió sólo en tres columnas Bollinger, sin cambiar los recuentos. Preparar contraste pareado de unidades relativas causales, no cambiar el reloj ni promover por menor desplazamiento.

**Refit relativo:** [548](548_relative_refit/README.md). Las ventanas fuera de rango del encoder bajaron de 1.012 a 349, pero el MAE 2022 quedó en 1,377274 frente a 1,376287 del refit original y 1,376454 de la mediana. Ambos pararon en 179 y restauraron época 1. No promover; aislar aprendibilidad temporal del margen en TRAIN antes de otra búsqueda.

**Retorno a la estrategia de dos fases EURUSD:** [549](549_eurusd_execution_bridge/README.md). Con 61 entradas y señales reales del afinado, la brecha de ejecución de 467 es −36,56 puntos: comisión −11,62, deslizamiento −8,51, penetración TP −7,46, spread −6,23, swap −2,74. Los cuatro libros extremos se reprodujeron. No relajar el perfil ni promover; contrastar la repetición en años anteriores sin rediseñar usando 2024.

**Ejecución por año:** [550](550_eurusd_execution_years/README.md). Sobre 14.360 orígenes cronológicos y la misma estrategia, 2020/21 ya pierden sin fricción y 2022/23 pasan de +2,06/+12,79 % a −21,41/−7,68 %. Cuatro controles 505 reproducidos; no adoptar regla de lado ni relajar costes. Siguiente diagnóstico: valor del cierre a entrada fija vs efecto de liberar la posición.

**Cierre y ranura:** [551](551_eurusd_exit_slot/README.md). 45 cierres en 1.666 órdenes: 24 útiles y 21 perjudiciales, neto pareado -357,47 USD. La reutilización restó retorno en tres años. Mantener hasta barrera/calendario tampoco dio un año positivo. Antes de ajustar, medir oportunidades realmente observables de intervenir antes del SL.

**Reloj de salida:** [552](552_exit_clock/README.md). De 1.023 destinos SL: 215 en vela de entrada, 1 con turno sin pronóstico, 785 con pronóstico sin disparo y 22 evitados. En 784 de los 785 ningún horizonte proyectó el SL. Aislar objetivo estacional, error predictivo y excursiones intrabar antes de cambiar la regla.

**Objetivo y toque de barrera:** [553](553_exit_target_bridge/README.md). Entre 785 stops no señalados, en horizontes observables hasta la vela de salida: predicción estacional 0, estacional real 367, cierre real 398, primer toque intrabar 785. Los futuros son controles retrospectivos. Contrastar una base causal de primer toque con y sin pronóstico estacional, no reajustar umbrales por estos resultados.

**Primer toque causal:** [554](554_causal_exit/README.md). Estado solo AUC 0,683/0,727/0,718, mejor Brier que al añadir estacional en los tres años. Cierres a unidades fijas +357,88 USD vs HOLD, intervalo semanal incluye cero; combinado -725,89 USD. Conservar el control y contrastar directamente valor neto de cerrar, no promover.

**Valor de salida:** [555](555_exit_value/README.md). El estado con margen previo dio +1.943,39 USD frente a HOLD, +1.585,51 frente a 554, concentrados en 2022; sin margen perdió 2.583,20 USD. Intervalos cruzan cero. Auditar transferencia del margen con pesos congelados antes de reentrenar.

**Transferencia del margen:** [556](556_margin_transfer/README.md). Estado en 2023: de +3,02 a -0,80 USD/apertura; cambio de mezcla +0,62 y cambio dentro de bandas -4,44. La banda baja pasó de +6,42 a -9,84 USD/cierre. No ajustar sobre 2023; medir sensibilidad a las semanas del trimestre de calibración.

**Influencia semanal del margen:** [557](557_margin_week/README.md). Antes de 2023, el margen de estado cambió en 6/13 omisiones y en 14/107 órdenes; +322,65 USD en calibración completa frente a -772,62 USD al puntuar semanas excluidas. No promover; separar este diagnóstico retrospectivo de una selección estrictamente secuencial.

**Margen semanal cronológico:** [558](558_weekly_forward/README.md). El semanal quedó por debajo del fijo en 2021, 2022 y 2023 en ambos brazos. Estado +1.115,84 vs +1.943,39 USD sobre HOLD; combinado -183,75 vs +1.110,92. No adoptar la recalibración ni extender la búsqueda de ventanas en este panel.

**Refit semanal del cerrador, margen fijo:** [559](559_weekly_closer_refit/README.md). Estado -1.131,92 USD frente a pesos fijos; combinado +131,06, ambos intervalos incluyen cero. No promover. Contrastar el cerrador fijo contra HOLD en una cuenta de una ranura con reentrada, sin reoptimizar.

**Cuenta de una ranura:** [560](560_frozen_account/README.md). Cierre congelado sin reutilizar +2.081,49 USD vs HOLD en tres cuentas anuales; reutilizar resta 3.182,71 USD. Cuenta libre negativa los tres años. No promover; aislar movimiento y costes de las entradas adicionales antes de intentar otro filtro.

**Coste de entradas adicionales:** [561](561_reentry_costs/README.md). 702 entradas exclusivas: movimiento bid a bid +453,41 USD, coste neto 4.373,35, resultado -3.919,94. En 2021/22 ya perdían en bruto. Antes de filtrar, contrastar capacidad de discriminar oportunidades netas con información disponible al abrir.

**TP proyectado / coste al abrir:** [562](562_entry_cost_rank/README.md). En 702 adicionales y 1.153 comunes, AUC 0,508 y 0,511; los dos intervalos de correlación incluyen cero. No convertir el cociente en filtro. El siguiente contraste separa distancia de objetivo y probabilidad de primer toque desde la apertura.

**Primer toque desde apertura:** [563](563_entry_first_touch/README.md). Barreras y reloj: AUC 0,669 para TP, 0,512 para ganancia neta; en reentradas 0,687 y 0,502. Añadir el pronóstico no mejoró consistentemente el Brier. No filtrar; contrastar directamente neto por unidad antes de considerar otra cuenta.

**Neto directo al abrir:** [564](564_entry_net/README.md). En las mismas 1.855 aperturas, RMSE 21,87 pips para la media previa vs 22,06 para barreras y 22,08 con estacional. Sólo 10 reentradas positivas según barreras: neto real -3,54 pips de media. El ajuste exclusivo con años previos de F tampoco mejoró. Cerrar esta línea de filtros sin reoptimizar ni simular una cuenta nueva.

**Transferencia temporal dentro de TRAIN, USDJPY H6:** [565](565_train_margin_transfer/README.md). Retoma 548. En 2019, 2020 y 2021 la cabeza superó a la mediana en ajuste y perdió en el año siguiente para ambos lados. Exceso normalizado +0,01741 [0,00797; 0,02692], 4.175 ventanas. Control plantado recuperado. No promover; comparar la reducción de error de ajuste con la de un control por bloques antes de otra arquitectura.

**Controles por bloques del ajuste H6:** [566](566_margin_block_null/README.md). Ganancia real 0,01295, por debajo de P95 de rotación 0,01462 y P95 conservando horario 0,01697. Igualaron o superaron la ganancia 7/49 y 9/49 controles. No promover ni afinar esta cabeza; finaliza la comprobación de aprendibilidad propuesta en 548.

**Inventario real, tarea 8:** [567](567_real_prefix/README.md). Se exportaron 2.101 aperturas hipotéticas USDJPY H6 anteriores a TRAIN con las mismas 66 entradas y etiquetas BUY/SELL verificadas. 5.600 → 7.701 ventanas (+37,52 %); no son ocho años completos. Contrastar añadir el prefijo sin cambiar la receta ni el monitor antes de generar datos sintéticos.

**Contraste autónomo de historia real:** [568](568_history_queue/README.md). Dos secuencias de tres refits completos en GPU y recarga en CPU. Añadir 2.101 filas no redujo el MAE frente al original en ninguna semilla; delta medio +0,0002951 (IC cruza cero). Tampoco supera al control de igual número de actualizaciones por época. No extender la búsqueda en este monitor ni promover por esta prueba.

**Despacho entre ramas y granularidad de ejecución:** [569–573](569_plan_queue/README.md). El cierre de 568 no bloquea la tarea 8. Validación M1/H1, control económico de sustitución y biblioteca empírica del primer minuto completados en CPU. 380/4.797 coincidencias económicas exactas; el modelo condicionado bajó el energy score de 0,89230 a 0,77246. No califica un generador completo; distinguir el estado del temporizador del de los experimentos.

**Segmentos, indicadores y minuto de apertura:** [574-577](574_segment_quotes/README.md). La restriccion fisica del minuto mejora el energy score a 0,69131. En 1.010 ventanas completas H6 el neto BUY simulado cambia de signo entre semillas; reconstruir el interior mejora la distancia del retorno bruto solo en 8/24 planes pareados. Conservar la correccion del minuto, no promover las cintas. Siguiente: aislar la programacion multisegmento contra bloques reales.

**Orden y sesgo de donantes:** [578-581](578_sequence/README.md). En las mismas 1.010 ventanas, permutar ternas o segmentos empeora la distancia H6 global en 17/24 semillas por brazo. Con igual inventario por hora, exigir una ventana dentro de una sola terna sube W1 de 3,849 a 5,506 pb (peor en 21/24). No hay empeoramiento consistente al condicionar por hora y volatilidad. Separar fronteras entre ternas de extremos de racha censurados antes de cambiar el generador.

**Cobertura de las ternas:** [582](578_sequence/582.json). De 1.207 ventanas omitidas, solo 171 cruzan entre ternas completamente cubiertas; 1.036 tienen cobertura parcial o nula. Siguiente: contrastar una mezcla con bloques reales para la parte no cubierta, conservando el orden de los pivotes.

**Mezcla de ventanas por cobertura:** [583-585](583_window_mixture/README.md). A cuotas de ajuste fijas, W1 H6 global 2,401 vs 3,677 pb original y 3,614 sin clase. Mejoran las cuatro excursiones frente al original en 24/24 semillas. El intervalo semanal frente a solo bloques reales incluye cero. Conservar como referencia de ventanas; verificar la transferencia a una sola trayectoria y los 66 indicadores antes de entrenar.

**Trayectoria unica:** [586-589](586_continuous_mixture/README.md). W1 H6 2,803 pb contra 3,677 original y 2,401 en ventanas independientes. Indicadores 0,213 vs 0,237 IQR, pero 787/1.010 ventanas de media mezclan fuentes. No entrenar: contrastar un plan de bloques no solapados antes del muestreo de origenes.

**Campaña automática de bloques no solapados:** [plan ejecutable](590_block_campaign/campaign.json), [informe](590_block_campaign/REPORT.md), [intervalos y resultados](590_block_campaign/RESULT.json). Se generaron las cintas antes de seleccionar las ventanas H6. Con 7 h no se reprodujo la mejora en 2020; automáticamente se probaron 21 h en ambos años. W1 de 21 h: 2,328 vs 3,677 pb original en 2021, pero 5,842 vs 4,097 en 2020. Cierre por criterio científico, no por falta de autorización. No seleccionar este generador para SAC.

**Contraste funcional de pesos y cola H6:** [597-598](597_weights/README.md). SAC (cuatro años): el retorno de validación pasó de +14,28 a -2,75 % y de +0,83 a -14,31 %; el deterioro no se atribuye solo al cabezal. En 568, dos de cuatro campeones superan marginalmente la salida constante inicial. Cintas de 21 h: defecto de cola en 2020 y exceso en 2021. Sin promoción.

**Actualizaciones SAC con crítico fijo:** [599](599_critic_fork/README.md). En 128 actualizaciones pareadas, fijarlo reduce los cambios de señal de 57 a 18 y de 122 a 45, pero su efecto sobre retorno de validación es -1,13 y +2,10 puntos frente a la actualización nativa. No adoptar como corrección general.

**Atribución de decisiones:** [600](600_decision_ledger/README.md). Dos órdenes de sustitución reconcilian -113,39 y +209,59 USD. En 123 de 124 discrepancias el nativo pidió NOP y el fijo una dirección. El coste adicional fue positivo en ambas semillas; el movimiento bruto cambió de signo. El beneficio de la orden aislada puede contradecir el beneficio de la cuenta.

**Criterio permanente:** aplicar el [protocolo de ventana de oportunidad](OPPORTUNITY_WINDOW.md) al diseñar y auditar comparaciones económicas. La próxima prueba de abrir frente a esperar antes de 2024 debe declarar ambas alternativas y medir por separado orden directa y continuación de cuenta. Esta adopción metodológica no es un experimento nuevo.

**Abrir frente a esperar antes de 2024:** [601](601_pre2024_open_wait/README.md). Sobre los desacuerdos ejecutables y con continuación nativa, +6,62 USD/apertura en la semilla 7 y −4,41 en la 19. Sólo una apertura coincide en hora y lado. No adoptar una regla; cruzar ambas continuaciones sobre el mismo panel de estados antes de atribuir la diferencia a la política.

**Cruce de origen y continuación:** [602](602_crossed_open_wait/README.md). 269 casos ejecutables comunes a ambas políticas. El grupo de oportunidades 7 superó al 19 bajo ambas continuaciones en cada uno de los cuatro años de TRAIN; cambiar la continuación en el mismo panel produjo efectos menores y de distinto signo según el año. Comparar con horas de control emparejadas antes de atribuir capacidad de selección.

**Controles de horario y volatilidad:** [603](603_matched_clock/README.md). En 85 pares de TRAIN, la ventaja neta caso menos control fue +18,95 y +22,60 USD, principalmente en la orden inicial. Los 17 casos ejecutables sin pareja tuvieron ventaja negativa frente a esperar. No promover; siguiente contraste: invertir sólo el lado sobre las mismas horas.

**Inversión del lado:** [604](604_flipped_side/README.md). En las mismas 85 parejas, invertir BUY/SELL cambia la ventaja a −14,31 y −13,44 USD. La dirección original fue mejor en promedio en los cuatro años, aunque en 2022 ambos lados superaron a sus controles. Sin promoción. Siguiente: replay secuencial con una cuenta y todos los desacuerdos del grupo 7.

**Cuenta secuencial 2020–2023:** [605](605_sequential_open/README.md). Con las 198 propuestas y una sola ranura, el lado original superó al nativo en +499,30 / +236,55 USD (7 / 19), con menor drawdown. En 2022 la diferencia anual con 19 fue −320,61 USD. Sin promoción; siguiente, validación temporal independiente manteniendo pesos y regla.

**Replay SAC posterior, 2025:** [606](606_forward_sac/README.md). Con los mismos actores y reloj padre reconstruido, las 60 propuestas dieron −380,03 / −216,43 USD respecto a los nativos; el DD aumentó en ambos casos. Los seis brazos perdieron. No promover ni invertir la regla; conservar como control negativo.

**Apertura frente a gestión en TRAIN:** [607](607_stage_stability/README.md). En 18 cuentas cruzadas, cambiar 7 por 19 estando plano aporta +6.777,87 USD a la diferencia nativa; estando en posición, −559,74. Se reprodujeron los seis libros de 605 y se verificaron 152 horas con ambas direcciones ejecutables desde el mismo estado. Siguiente: separar operar/esperar de elegir dirección antes de otro entrenamiento.

**Tipo de desacuerdo en apertura:** [608](608_flat_disagreements/README.md). Con gestor 7 fijo, operar/esperar explica +6.390,26 USD de +7.043,04 USD en TRAIN. Los lados opuestos valen más por caso, pero sólo hubo 34 horas ejecutables. La continuación redujo el beneficio de esperar de +2,69 a +1,15 USD/caso. Siguiente: controlar lado, hora y volatilidad en la selección de oportunidades; sin promoción.

**Aperturas comparables:** [609](609_matched_opportunities/README.md). En 140 parejas del mismo lado, reloj y volatilidad similar, +4,02 USD/pareja para 19 frente a 7, de los cuales +3,45 provienen de la primera orden. Cobertura del 10,2 %; 2021 invierte el signo. Sin promoción.

**Etiquetas densas de apertura:** [610](610_dense_openings/README.md). 19.197 horas con BUY y SELL ejecutables frente a esperar; 4.489 de ellas con cuenta nativa ocupada. Reproducidos todos los 3.648 desacuerdos de 608. Próximo: selector de dos ventajas, gestor 7 fijo y evaluación en cuenta secuencial; no confundir resultado retrospectivo con rendimiento aprendido.

**Selector planas frente a todas:** [611](611_dense_selector/README.md). En tres semillas de presupuesto igual, añadir horas ocupadas cambió el neto de validación 2024 en −353,50 / +281,04 / −505,83 USD. Los seis selectores operaron más y perdieron; no promover. Próximo: diagnóstico de valor en una sola intervención frente a sustituir toda la política de apertura.

**Una sola intervención:** [612](612_single_open/README.md). En 2024, sobre estados planos del 7, los seis selectores perdieron entre 3,68 y 6,69 USD por comando cambiado, incluso devolviendo el control al siguiente tick. Negativas ambas partes (primera orden y continuación); 11/12 pronósticos lado/cabezal no superaron el RMSE de cero en el estado estándar. Sin promoción.

**Partes de la ventaja:** [613](613_target_parts/README.md). Por desviación de puntaje, la asociación con la primera orden cayó de +8,57 USD en TRAIN a +0,98 en validación; con la continuación, de +0,49 a −0,42. Las aperturas adicionales pronosticaban cerca de +6 USD en ambos períodos, pero realizaron +5,83 frente a −4,58. Sin promoción.

**Mezcla frente a resultado interno:** [614](614_opportunity_mix/README.md). En celdas comunes de lado, puntaje y volatilidad, pasar a las frecuencias de 2024 manteniendo resultados TRAIN deja +5,41 USD frente a −2,91 realizados; cambio interno simétrico −9,44 USD. Cobertura 99,5/99,8 %. No recalibrar por mezcla; sin promoción.

**Hora frente a lado:** [615](615_time_side/README.md). En validación 2024, las aperturas adicionales mejoraron al control sin puntaje en +2,28 USD/orden: +0,81 por la hora y +1,47 por el lado. El neto absoluto siguió en −2,93. No promover ni autorizar entradas adicionales.

**Lado en aperturas del 7:** [616](616_native_entry_side/README.md). Sobre las mismas 186 aperturas de 2024, sustituir la dirección nativa perdió 8,20 USD por orden en promedio entre seis cabezales, frente a +2,44 en TRAIN. Ningún sustituto superó al 7 en validación. Cerrar esta variante sin promoción.

**Auditoría transversal 617:** [dictamen de reproducibilidad semanal](617_transversal_validity/README.md) e [inventario por ID](617_transversal_validity/INDEX.md). La paridad del SAC 299 no es convergencia; la procedencia del COT cambia materialmente su Sharpe. No calificar la actualización semanal ni descartar más historia basándose en sondas congeladas, pilotos cortos o tareas de pronóstico distintas.

**Contrato 618:** [calificación semanal EURUSD](618_weekly_qualification/README.md), con 52 cortes pareados, año interno de monitor, FIT operativo de 4/8 años íntegros, controles fijo/afinado/desde cero y criterios independientes de estabilidad, utilidad y plazo. Es diseño: siguiente entregable, manifiesto causal D1; no es una campaña lanzada.

**Precondición de 618:** [B0, convergencia de la base](618_weekly_qualification/BASE_CONVERGENCE.md). Orden: datos, paridad y registros → tres entrenamientos independientes sobre la misma historia → sólo si pasan, contraste semanal. Rige también para la calificación económica del conjunto de entradas antes del floating. No confundir el prefiltro de fase 1 ni el cierre local congelado 351 con esa calificación. B0 no ejecutado.

**Corrección B0:** la condición para investigar es una meseta activa y reproducible, no un retorno positivo. El análisis de curvas al finalizar cada ajuste separa estabilidad y nivel económico; un pico no recuperado no se atribuye al modelo tardío. La utilidad neta y el riesgo siguen siendo requisitos distintos antes de promoción.
