# 625. Epoca cero, barrera entre epocas y auditoria de recepcion

Ensayo tecnico H4. Cuatro expertos, 61 entradas, misma inicializacion y contrato
que 623/624. Se simulan ambos libros con costes antes del primer gradiente.
La inicializacion exige cero lotes, cero filas visitadas y Adam vacio. La epoca 1
abre ese checkpoint, no reinicia una red en su lugar. En cada epoca posterior se
usan las 1.305.679 etiquetas elegibles y se comprueban los cuatro expertos.
Los lotes no son operaciones independientes. FIT 2020-2023; monitor 2024 hasta
el 30 de diciembre exclusivo; cada libro parte de 10.000 USD.

| Epoca | Neto FIT (USD) | Neto monitor (USD) | Entradas monitor | Evento |
|---:|---:|---:|---:|---|
| 0 | -5.782,26 | -623,20 | 385 | Solo referencia. No participa en paciencia ni seleccion. |
| 1 | -3.058,35 | -96,57 | 50 | Sin campeon elegible. |
| 2 | -6.852,00 | -1.968,84 | 801 | Primer campeon elegible por actividad, no modelo promovido. |
| 3 | -2.769,69 | -2.313,27 | 817 | Se mantiene el campeon 2. |

[Curva CSV](CURVE.csv), [grafico](CURVE.png) y [evaluabilidad](REVIEW.json).
La barrera comprueba cobertura y scores, reproduce ambas cuentas y sella la
instruccion para los cuatro roles. Cada trabajador valida que es la instruccion
de su ejecucion/epoca y que su checkpoint coincide antes de consumir un lote.
Controles negativos: instruccion ausente, cuarteto incompleto, libro alterado,
checkpoint distinto o intento de epoca 4. El emisor reconstruye el controlador
desde la secuencia guardada de observaciones reales. Las epocas 1-3 deben
igualar las proyecciones y libros de 624. En este tramo corto solo se prueban
eventos naturales de arranque, continuacion y registro de campeon. No hay
restauracion natural, parada por paciencia ni certificacion B0.

**D1:** [inventario](RECEIPTS.json) de nombres de campos en 438 archivos de
recuperacion. Incluye cabeceras CSV, claves JSON, esquemas Parquet y columnas de
catalogos DuckDB abiertos en solo lectura, no el contenido de paquetes
comprimidos ni fuentes externas. En el archivo horario Bid de FXCM, 2020-2024,
available_at coincide con timestamp + 1 h en 30.729 barras EURUSD y 30.684
GBPUSD; no hay archivos equivalentes de los otros tres cruces en esa coleccion.
La etiqueta de cierre no acredita recepcion contemporanea. No se sustituyo
la fuente del modelo ni se elimino ninguna observacion.

**Reproduccion:** `DUAL_HOST=<equipo-dual> bash tools/run_role625.sh <replica-622> <salida-623>`.
La auditoria CPU independiente usa `python -m tools.role625_receipts <archivo-de-recuperacion> <salida.json>`
con DuckDB 1.4.3 y PyArrow. No escribe en los catalogos. Siguiente dependencia
de calificacion: distinguir formalmente un experimento retrospectivo de barras
cerradas de una prueba de disponibilidad a la hora de operar; integrar/restaurar
la decision del controlador en la barrera para epocas tardias y probar su
recuperacion antes de la campana. No se lanza semanal, DEAP ni seleccion.
