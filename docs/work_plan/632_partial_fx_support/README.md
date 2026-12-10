# 632. Sensibilidad a velas parciales y a sus 257 barras de historial

Contraste retrospectivo D1, no gobernante. Regla candidata definida por calidad de
barra, no por PnL: exigir OHLC H1 reconstruible con dos M30 finitas en los cuatro
cruces, para las 257 barras de origen de cada uno de los 13 slots de la ventana.
Los 257 son observaciones sobre el reloj del productor, no horas naturales. Se
mantienen el calentamiento anterior a 2016 y el reinicio del productor del
tramo comun en 2020. No se inventan precios, no se compacta el historial antes
de construir features y no se cambian folds, estimadores ni escala.

| Tramo | Ventanas originales | Parcial en slot | Solo en calentamiento | Quedan con regla completa |
|---|---:|---:|---:|---:|
| 2016-2019 | 24040 | 1 | 0 | 24039 |
| 2020-2023 | 24026 | 104 | 1918 | 22004 |
| Monitor 2024 | 6162 | 13 | 268 | 5881 |

Recuento por ventana unica, no suma por activo. H8 FIT pasa de 48066 a
46043. Se revisaron tambien todas las barras de calentamiento que no formaban
parte de los slots: ninguna excepcion adicional a 631 en ese soporte. Los
cuatro cruces intervienen en la admision por la disponibilidad historica del
wavelet de fortaleza USD del panel padre. No son primitivas de las 61
columnas de precios EURUSD/calendario del modelo seleccionado. Reconstruccion
del tensor completo exacta desde el parquet de 619, y hashes especificos de
las ventanas retenidas en [SUPPORT.json](SUPPORT.json).

## Efecto en cuenta

Mismos cuatro expertos E3 de 631, sin entrenamiento ni seleccion. Control
completo igual al libro publicado en 631, transaccion por transaccion.
Cada GPU repitio los logits FIT y monitor del rol correspondiente y despues
la inferencia en los ticks retenidos. En las 8 combinaciones rol/historia el
control completo fue exacto; con lotes compactados el maximo cambio absoluto
de logit fue 3.82e-6 o menos y no cambio ninguna orden, coste ni saldo frente
a usar los logits originales en **ese mismo reloj estricto**. La cuenta
mantiene todas las barras de mercado, SL, TP y cierre obligatorio incluso si
no se consulta la politica en una hora.

| FIT | Regla de consulta | Ordenes FIT | Neto FIT USD | Ordenes 2024 | Neto 2024 USD | DD max 2024 |
|---|---|---:|---:|---:|---:|---:|
| 4 anos | Original | 560 | -1428.17 | 206 | -545.40 | 6.46% |
| 4 anos | Solo slots | 557 | -1473.53 | 206 | -545.40 | 6.46% |
| 4 anos | Completa | 506 | -1254.57 | 201 | -541.81 | 6.43% |
| 8 anos | Original | 5242 | -8958.27 | 1265 | -5088.63 | 51.33% |
| 8 anos | Solo slots | 5237 | -8952.44 | 1262 | -5092.93 | 51.37% |
| 8 anos | Completa | 5077 | -8849.44 | 1180 | -5009.92 | 50.55% |

Cada libro empieza en 10000 USD. [RESULT.json](RESULT.json) incluye las GPU,
scores, lados, costes, motivos de cierre y huellas de acciones, trades y equity.
La regla modifica oportunidades aunque no cambie la representacion. Esto no
prueba que las horas parciales causaran la falta de convergencia ni que
el proveedor original hubiera publicado las velas a tiempo.

## Automatizacion

Se regeneraron los 36 libros por ejercicio y horizonte bajo riesgo 629.
[LABELS.json](LABELS.json) compara por rol las filas con la misma decision y
origen de posicion. En 2016-2020 no hay diferencias. En FIT desaparecen
89747 alternativas y en monitor 22384, sin altas. Entre las comunes cambian
23 filas en 2023 (8 OPEN_BUY, 8 OPEN_SELL, 4 CLOSE_BUY, 3 CLOSE_SELL);
ninguna cambia el signo del target ni la madurez. Son ejemplos por posicion
y horizonte, no trades independientes. No basta filtrar el viejo fichero
si la magnitud de la ventaja alimenta la conversion a payoff.

Decision: conservar tablero y etiquetas estrictos como **variante** y los
originales como control. Antes de B0, fijar un unico contrato de
disponibilidad retrospectiva, incluidas las excepciones de calendario, y
vincular la barrera de epocas a los hashes de ese reloj y sus etiquetas. No
elegir reloj mirando el beneficio del monitor. No se certifico disponibilidad
live, no hubo pasos de optimizador y no se hizo un refit semanal.

Desde el checkout con los padres locales de 630/631:
`DUAL_HOST=<equipo-dual> SINGLE_HOST=<equipo-simple> bash tools/run_role632.sh /var/tmp/role632.<id-nuevo> /var/tmp/role630.postboot-01 /var/tmp/role631.boundary-01`.
El coordinador autentica los parquets y distribuye el reloj. Se solapan la
simulacion contrafactual anual en CPU y las cuatro inferencias GPU (dos brazos
secuenciales por rol). Las cuentas esperan a las cuatro proyecciones; las
etiquetas se publican localmente solo al completar los 36 libros. Los hashes
de evidencia no sustituyen a logs de recepcion contemporanea.
