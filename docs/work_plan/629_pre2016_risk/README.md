# 629. Riesgo anterior al inicio de ambos brazos reales

Continuacion D1 de [628](../628_h8_admission/README.md). Calibracion retrospectiva
de etiquetas; no es una optimizacion de la red, cambio del monitor ni permiso para B0.

| Requisito | Prueba y resultado |
|---|---|
| Informacion estrictamente anterior a 2016 | Filtros de lectura por cierre 2012-2015; pins de H1/M30 y receta de 619. Una semana que cruza el corte no se usa, ni parcialmente. |
| Calendario independiente de huecos | Semanas ordinarias NY domingo 17:00 a viernes 17:00, DST local. Ninguna semana con 24/25/31 de diciembre o 1 de enero. Exigir 120 H1 completas, cada una con OHLC exacto de dos M30; semana incompleta se descarta, no se convierte en dos sesiones. No acredita horas de festividad del broker, hora efectiva de recepcion ni completitud fuera de esta muestra. |
| Datos | De 24.948 H1 a 23.760, 198 semanas completas; por ejercicio: 6.000, 5.880, 6.000, 5.880 barras. De 209 semanas candidatas, 8 excluidas por festivos de investigacion, 2 por M30 y 1 por corte. [Recibo](DATA_CHECK.json). |
| Reloj y objetivo | 19.008 aperturas horarias elegibles, +12 h tras apertura, sin abrir en las ultimas 12 h. El oraculo DEAP elige entre los tres pivotes siguientes de la semana; la referencia de riesgo usa solo caminos positivos que se liberan antes o en el cierre forzado. No es rentabilidad de cuenta. |
| Busqueda | Cuatro workers CPU: H3/H6/H12/H24. Por horizonte 20 individuos, 300 generaciones, semillas 7/19/43, cache nueva por horizonte compartida solo entre sus tres semillas. Misma funcion de fitness y decodificacion de la calibracion de octubre (implementacion de `zigzag_opportunity_deap.search`). Depth [2,96], backstep [1,min(24,depth-1)], deviation [1,120] pips a 0,1. Deviation se conserva por compatibilidad: no tiene efecto en este motor para valores no negativos. |
| Integridad del motor | Respecto al hash de ZigZag del experimento de octubre, el unico cambio del fuente es una nota en el docstring inicial sobre deviation (`28ad98e..722c615` en heuristic-strategy). Se guardan los hashes efectivamente ejecutados. Costes asumidos de la receta, no spreads historicos observados. |
| Salida | Verificar cada precio, beneficio, MAE, drawdown y duracion de los caminos completos del ganador por direccion/horizonte. Solo despues generar `RISK.json` final con 8 filas, usando el convertidor original. Exigir soporte y referencias positivas. No modificar el antiguo RISK. |
| Etiquetas | Segundo proceso CPU: verificar procedencia, recalcular ambos lados y los cierres alternativos a todos los horizontes en 2016-2023 y monitor 2024. Un archivo por ejercicio/horizonte; H4 y H8 referencian **los mismos** 16 archivos de 2020-2023. Control repetido 2023 H3 desde ambos constructores, igualdad exacta de matrices. El monitor no interviene en DEAP. |

Scripts y tests: `python -m pytest -q tests/test_role629_risk.py tests/test_role628_h8.py tests/unit/test_zigzag_risk_profiles.py`.
En la raiz del checkout con los datos versionados, con `PYTHONPATH=.` y un hilo
BLAS por worker:

```bash
python -m tools.role629_risk "$OUT" &&
  python -m tools.role629_replay "$OUT"
```

En el host de datos, salida local `~/.local/state/agent-multi/629-risk-2012-15`.
Seguimiento: `h*-progress.json`, recibos por semilla y libro de evaluaciones.
Dos unidades de usuario independientes de la sesion del chat: `musashi629-risk`
y `musashi629-labels.path` (activada por la publicacion atomica de `RISK.json`).
Estado terminal del replay: `paired-labels/LABELS.json`; una etiqueta parcial
no habilita ninguna etapa. No se ha programado un reentrenamiento semanal.

**Resultado de la calibracion.** Las 12 cadenas (4 horizontes x 3 semillas)
terminaron. En 129.208 caminos completos auditados, maximo error absoluto 0.
Tiempo de pared incluido el control de datos: 298 s. [Perfiles](PROFILES.json)
y [tabla que consume el simulador](RISK.json). Las referencias son medianas en
pips de los caminos positivos compatibles con el calendario: TP bruto y maxima
excursion adversa desde la entrada (MAE), no el SL colocado por el motor.

| Horizonte | Depth / backstep | Fitness del oraculo | BUY TP / MAE | SELL TP / MAE |
|---|---|---:|---:|---:|
| 3 h | 3 / 1 | 0,27121 | 24,1 / 9,1 | 22,8 / 9,4 |
| 6 h | 4 / 3 | 0,22867 | 30,9 / 11,1 | 29,2 / 10,9 |
| 12 h | 8 / 4 | 0,15978 | 41,0 / 13,9 | 40,1 / 14,2 |
| 24 h | 12 / 11 | 0,10132 | 51,4 / 19,0 | 52,0 / 18,1 |

**Replay terminado.** [Manifiesto de las etiquetas](LABELS.json): 32 archivos
de FIT de H8 (16 compartidos exactamente con H4), cuatro de monitor y un
control adicional de paridad superado. En 2016-2019, con el mismo reloj de
628, **29.215 de 152.544** etiquetas de apertura cambiaron entre ventaja
positiva y no positiva. Para cierre (mismo horizonte, tick y origen de la
posicion), cambiaron de signo 66.489 de 432.327 filas comunes BUY y 75.997 de
448.858 SELL. Otras alternativas desaparecen o aparecen al variar cuando se
liquida la posicion. [Desglose por rol](TARGET_DELTA.json). Son alternativas
contrafactuales, no operaciones independientes ni rendimiento del modelo.

**Comprobacion separada de los cuatro blackouts de 397.** En las ventanas
2018-12-24/27, 2018-12-31/2019-01-03, 2019-12-24/27 y 2019-12-31/2020-01-02
(fin exclusivo, UTC), el archivo H1 contiene 58, 49, 58 y 24 barras. El
prefijo de H8 termina antes de 2020: por eso excluye **187**, no 189.
Hay dos barras de 2020 en el ultimo intervalo. Al reconstruir OHLC exacto con
las dos M30 correspondientes, coinciden 58, 48, 57 y 24 respectivamente.
Esto prueba que hubo cotizaciones, no establece un horario contractual del
broker; no se alteraron ni el reloj de H8 ni las ventanas comunes de 628.
