# 631. Restauracion entre epocas y auditoria de horas incompletas

Continuacion tecnica de 630, no una calificacion B0. Datos reales, mismas 61
columnas y ventanas de 13 observaciones; cuatro especialistas entrenables,
no el SAC monolitico. FIT H4: 2020-2023; FIT H8: 2016-2023. Monitor comun:
2024-01-01 a 2024-12-30 exclusivo. Riesgo ajustado exclusivamente en 2012-2015
(629). No se utilizo el monitor para ajustar medias ni seleccionar una epoca.

## Prueba de restauracion

Cada GPU continuo un rol desde su E1 verificada en 630. E2 completa con AdamW
a 3e-4; E3 completa desde los pesos y Adam de E1, con RNG al final de E2,
orden de ejemplos de E3 y LR 6e-5. Dos procesos distintos ejecutaron esa
misma restauracion en cada GPU para cada historia. No hubo dos implementaciones
independientes ni un plateau natural: E1 fue un ancla impuesta, no un campeon
elegido en validacion. Se paso por todas las filas, incluido el ultimo lote
incompleto. El cursor de Adam y el estado final completo se comprobaron en las GPU.

| Historia | Epoca | Ordenes FIT | Neto FIT USD | Ordenes monitor | Neto monitor USD | DD max monitor |
|---|---|---:|---:|---:|---:|---:|
| H4 | E2 | 3041 | -5448.99 | 1279 | -5514.28 | 55.21% |
| H4 | E3 restaurada | 560 | -1428.17 | 206 | -545.40 | 6.46% |
| H8 | E2 | 3944 | -7613.56 | 887 | -2998.18 | 30.52% |
| H8 | E3 restaurada | 5242 | -8958.27 | 1265 | -5088.63 | 51.33% |

[BOOKS.json](BOOKS.json) incluye las seis parejas de libros FIT/monitor,
desglose por direccion, costes y motivos de cierre. En H4 y H8, la repeticion
de E3 dio igualdad exacta de registros de cada trade en orden, comandos de
cada barra y curva de equity. Se concilio bruto menos costes por trade y neto
contra saldo al cierre. La diferencia entre E2 y E3 mezcla restauracion,
orden de lotes y LR; no mide el beneficio causal de bajar el LR.

## Velas excepcionales

[CLOCK.json](CLOCK.json) contiene las fuentes FXCM H1 y M1 fechadas, hash,
primera/ultima observacion y conteo por media hora. En los 20 casos el OHLC
local H1 es exactamente el OHLC del unico M30 local disponible. En los 12
casos donde falta la segunda mitad, FXCM tiene 60 minutos. En los ocho donde
falta la primera, FXCM tiene 4-21 minutos; en dos hay tambien cotizaciones
en la primera mitad. Diferencias OHLC local vs FXCM H1: 2.3-24.9 pips. Un
proveedor distinto confirma actividad, no igualdad de precios ni recepcion
contemporanea. No se sustituyeron datos ni se excluyeron ventanas.

## Reproduccion y decision

Con las replicas verificadas de 630: `DUAL_HOST=<host-dual> SINGLE_HOST=<host-simple> bash tools/run_role631.sh /var/tmp/role630.<base> /var/tmp/role631.<nuevo>`.
El coordinador espera a los cuatro roles, recupera las proyecciones y calcula
los libros en CPU. Contraste independiente: `python -m tools.role631_clock /var/tmp/role631.<nuevo>`.
Pruebas negativas: `python -m pytest -q tests/test_role631_books.py`.

Proximo requisito D1: explicitar la politica para una hora parcial, medir por
separado el impacto en slots directos y en el historial de calentamiento de
los productores, y versionar cualquier cambio de soporte para ambos brazos.
No iniciar B0, reentrenamiento semanal ni seleccion con estos dos puntos.
