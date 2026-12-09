# 628. Cuatro contra ocho ejercicios reales: comparabilidad del primer fold

**Resultado:** se puede duplicar la historia sin sintetizar datos, reducir la
ventana, cambiar de entradas ni tocar el monitor. Esto califica los artefactos
para un contraste retrospectivo; no demuestra que el aprendizaje mejore.
No se ha entrenado ninguna red, empleado un encoder congelado ni leido 2025.

| Periodo UTC (hora de decision al cierre) | Barras en el prefijo | Ventanas elegibles de 13 x 61 |
|---|---:|---:|
| 2016 | 6.214 | 5.909 |
| 2017 | 6.182 | 6.182 |
| 2018 | 6.138 | 6.125 |
| 2019 | 6.120 | 5.824 |
| FIT comun 2020-2023 | | 24.026 |
| Monitor comun 2024, hasta 30 dic. exclusivo | | 6.162 |

**Contrato de entradas.** Parquet reparado en 619, 13 observaciones a stride 2,
transformaciones y escala de 620 ajustada solo en el FIT comun. Se comparan
timestamps, slots y tensores contra sus tres hashes por split. No se admiten
las 562 ventanas nuevas que produciria liberar el reloj de H4. El prefijo usa
EURUSD real y el prerrequisito de 257 cierres observados de cada uno de los
cuatro cruces en todos los slots, con calentamiento previo. Este mecanismo
reproduce H4 en 621; extenderlo fuera de H4 es una regla declarada, no prueba
de recepcion en vivo en 2016. Alterar solo cotizaciones posteriores al corte
de julio de 2018 cambia 8.874 decisiones elegibles posteriores, ninguna previa.

**Contrato de etiquetas.** Se repiten 16 libros anuales (cuatro horizontes por
cuatro ejercicios) con la mascara nueva y cotizaciones reales; no se infieren
etiquetas filtrando el cache. Un libro adicional de 2023 H3 controla el tramo
comun. Las cifras cuentan alternativas orden/horizonte; no son operaciones
ejecutadas ni observaciones independientes. Se conservan la purga y los
limites anuales del generador de referencia en ambos brazos.

| Rol | Filas antiguas del prefijo | Filas regeneradas | Excluidas | Etiquetas positivas nuevas (total) |
|---|---:|---:|---:|---:|
| OPEN_BUY | 78.044 | 76.272 | 1.772 | 34.833 |
| OPEN_SELL | 78.044 | 76.272 | 1.772 | 38.217 |
| CLOSE_BUY | 652.525 | 633.905 | 18.620 | 349.766 |
| CLOSE_SELL | 681.950 | 662.484 | 19.466 | 330.214 |

Dos ejecuciones produjeron hashes identicos del tensor H8 y los 17 libros.
En las filas compartidas no cambia ningun valor, ni la madurez. Las filas
del prefijo representan 19.068 ticks distintos por abridor y 18.519/18.541
por cerrador BUY/SELL, sin sumar horizontes ni posiciones. Los identificadores
incluyen tanto decision como origen de la posicion. [Recibo](AUDIT.json):
conteos por rol, horizonte y ejercicio, madurez, hashes, ticks distintos sin
sumar horizontes. Los archivos grandes permanecen en el almacen local.

**Limites y siguiente paso.** La tabla fija de riesgo proviene de 2020-2023:
era conocida al inicio del monitor 2024 y no entra como feature, pero no era
una regla disponible en 2016. No confundir backfill de targets con historico
de una politica ya ejecutable. Para esta segunda afirmacion se necesita un
perfil anterior a 2016 y regenerar las etiquetas de **ambos** brazos bajo ese
perfil. Quedan pendientes recibos de disponibilidad de fuentes y cuatro
exclusiones navidenas de investigacion. Mantener los criterios D1-D5 de 618.
Tras la admision, comparar desde inicializacion emparejada (7, 19, 43),
cuatro expertos completos, misma arquitectura, riesgo, monitor y medida de
convergencia; registrar los pasos de optimizador y ticks unicos por origen.
No usar el PnL de 2024 para elegir una nueva tabla de riesgo.

Reproduccion: desde el checkout que dispone de los artefactos 397/619/620,
`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.role628_h8 <directorio-nuevo> --workers 6`.
Publica atomicamente al superar los controles. Pruebas: `python -m pytest -q tests/test_role628_h8.py`.
