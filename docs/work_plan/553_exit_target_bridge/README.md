# 553. Una predicción estacional perfecta no resuelve el cierre

[Protocolo previo](PROTOCOL.md), commit `369e5e17`. Mismo EURUSD 2020-2023,
mismas órdenes y mismos turnos reales de 552. No hubo entrenamiento ni
simulación con dinero nuevo. Se comprobó el número de informes y el primer
disparo original por posición antes de restringir los horizontes. En cada
informe el primer toque horario se reconcilió con la salida pasiva de 551.

**Lectura de la tabla:** número de posiciones en las que al menos un informe
indicaría SL antes de TP según esa representación. El denominador es el
subgrupo de 785 SL con pronóstico pero sin disparo de 552 (o su intersección
con el soporte estricto); no es precisión ni rentabilidad de un clasificador.

| Soporte y horizontes | Posiciones | Estacional predicho | Estacional real | Precio ejecutable al final | Primer toque intrabar |
|---|---:|---:|---:|---:|---:|
| Ocho horizontes observables | 545 | 0 | 347 | 459 | 545 |
| Mismos informes, hasta la vela de salida pasiva | 545 | 0 | 223 | 251 | 485 |
| Horizontes observables, sin exigir 48 h | 785 | 0 | 557 | 679 | 785 |
| Mismos informes, hasta la vela de salida pasiva | 785 | 0 | 367 | 398 | 785 |

**Qué se aprendió.** En la última fila, sustituir el pronóstico por su
objetivo exacto revela 367 SL y deja 418 sin disparo. Al pasar del estacional
real al precio de cierre se ganan 98 casos y se pierden 67: no son conjuntos
anidados. El paso de cierres a recorrido intrabar añade 387 casos sin perder
ninguno. Ni un predictor perfecto de los cierres en esos horizontes describiría
todos los toques. El intrabar usa futuro real, prioridad del stop en las
barras duales, spread en SELL, penetración TP y calendario: es la referencia
del simulador, no una señal que se pueda conocer al operar.

**TP cortados.** El control de horizontes observables incluyó las 17
posiciones. Sin censura temporal, P/S/C/I señalan SL en 12/4/0/0; hasta
la vela de salida, en 0/2/0/0. El controlador original sí disparó en las
17: no se ha reinterpretado como error de reproducción la retirada de
horizontes en estos controles. En los 22 SL que el controlador *sí*
evitó, la restricción por vida también deja un solo disparo de P. No usar
la fecha de la futura salida pasiva como regla operativa.

**Cobertura.** De 1.666 posiciones, 1.369 tenían algún informe (11.391
turnos). La exigencia principal de ocho horizontes observados en el mismo año,
con barras contiguas y sin rellenar huecos, deja 881 posiciones y 5.511
turnos: excluye 488 posiciones con informes y 5.880 turnos. Como sensibilidad
adicional, admitir el prefijo contiguo observable de 1/2/3/4/5/6/24/48 h
recupera las 1.369 y los 11.391; a cada turno se comparan los cuatro brazos
con la misma cobertura. La censura por vida admite el cierre de la vela
terminal, potencialmente posterior al fill; no es observación ejecutable en
tiempo real. No se evaluaron ventanas posteriores al cierre efectivo del agente.

**Decisión:** no afinar los umbrales sobre estos oráculos. El siguiente
contraste útil es una línea base causal para probabilidad de SL antes de TP
con distancia a ambas barreras en ATR, lado y tiempo al corte, contra la
misma base más pronósticos estacionales. Evaluar por bloques cronológicos,
calibración y utilidad neta por orden al cerrar frente a mantener. Distinguir
capacidad de anticipar un SL de que sea económicamente correcto cerrar ya.

[Resumen por destino](summary.csv) · [Ganancias y pérdidas de detección
pareadas](transitions.csv) · [Decisiones](decisions.csv.gz) ·
[Posiciones](positions.csv.gz) · [Soporte y huellas](support.json).
Reproducción: `python -m tools.role553_exit_target_bridge SRC MARKET RECIPE FOLDS`
(argumentos de 551). P/S/C en el detalle indican primer horizonte SL (0 si no);
I es binario. Las diferencias estacionales se verificaron frente a las
etiquetas archivadas donde éstas son finitas.
