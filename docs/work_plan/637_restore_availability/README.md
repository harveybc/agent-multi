# 637. Qué se restaura y qué sabía el modelo al decidir

Auditoría técnica, sin entrenamiento científico nuevo. Dos hipótesis independientes: que D5 pudiera confundir los pesos evaluados con los usados en la siguiente actualización; y que la reconstrucción de un valor histórico bastara para acreditar su disponibilidad al decidir.

| Requisito | Intervención y resultado |
|---|---|
| Historia de restauración real | Se releyeron en orden los 42 registros E0-E41 del experimento 626, de **otro** reloj. El selector reconstruyó los permisos archivados: al terminar E40 conservó E40 como época evaluada, restauró el cuarteto de E4 para E41 y redujo LR de 3e-4 a 6e-5. E41 partió de E4, no de E40. [Cadena por época](HISTORICAL.json). |
| Estado real, estímulo controlado | En H4/H8 estrictos se cargaron los cuatro modelos y sus cuatro AdamW de E1. Se aplicó una perturbación comprobable a todos y se inyectaron observaciones sin mejora hasta E40. Tras restaurar, se comparó cada tensor del modelo, buffers y estado completo del optimizador, con excepción del cambio deliberado de LR. Ocho de ocho coincidieron y no se rebobinó el RNG de CPU. No hubo 40 épocas de FIT. [Prueba estricta](STRICT.json). |
| Registro D5 | Antes, el escritor de E0/E1 fijaba `restored=False` y recreaba las referencias. Ahora el selector registra el evento observado, ambos LR, el cuarteto evaluado, el siguiente y la época que gobierna el reloj. Para E0/E1 la decisión anterior no era incorrecta. La prueba unitaria fuerza dos reducciones sucesivas y rechaza una época duplicada. |
| Disponibilidad de las 61 columnas | [Inventario individual](D1.json) enlazado por receta y verificación de archivos. 7 valores son funciones del reloj; 1 depende del calendario de cierres; 48 del precio EURUSD; 5 del precio y de productores ajustados antes de 2016. Se contrastaron 55.770 barras de archivo y 52.296 barras distintas efectivamente usadas en ventanas estrictas. El inventario previo de 438 archivos no certifica recepción contemporánea. |

**Defecto de calendario.** En primavera y otoño, sumar 24 horas transcurridas no equivale a ir a la siguiente fecha civil a las 16:00 en Londres o a las 10:00 en Nueva York. Un cálculo independiente contra esas horas locales da 27 y 108 discrepancias respectivamente; 25 y 102 caen en barras de las ventanas estrictas. Las otras cinco columnas de reloj coincidieron. Es un error de valor, no evidencia de acceso al futuro; se comprobó la convención diaria de la receta, no la ocurrencia de un fixing bancario en festivos.

Se generó un panel independiente con las dos columnas corregidas, sin cambiar las otras 59, y se rehízo el escalador exclusivamente con el FIT prescrito por la receta. Las marcas y los slots coinciden con los originales. [Hashes e impacto](IMPACT.json):

| Tramo | Ventanas estrictas | Con algún valor horario bruto corregido |
|---|---:|---:|
| 2016-2019 | 24.039 | 396 |
| 2020-2023 | 22.004 | 337 |
| Monitor 2024 | 5.881 | 99 |

Tras la normalización, **todas** las ventanas difieren en algún valor de esos dos canales porque cambiaron las constantes de TRAIN. Los otros 59 canales normalizados siguen idénticos bit a bit. El parquet y la receta de la repetición están en `/var/tmp/role637.final-01/clock/`; los resultados 633-636 conservan su identidad original, no se les atribuye el panel corregido.

**Decisión D1:** admitir la reconstrucción únicamente para investigación retrospectiva bajo el supuesto explícito de disponibilidad al cierre, las excepciones del calendario histórico y la máscara estricta de los cuatro cruces. No certificar que las cotizaciones o las excepciones llegaron a tiempo en una instalación real. Un proveedor futuro necesitará timestamps de recepción y un calendario con versión efectiva para sostener esa afirmación. La corrección de los relojes no cubre ese requisito.

**Reproducción:** `DUAL_HOST=<host-cierres> SINGLE_HOST=<host-apertura-venta> bash tools/run_role637.sh <salida-nueva> <base-633> <base-625> <base-626>`. Recupera los checkpoints verificados y ejecuta los tres trabajos independientes en CPU, incluidos los dos historiales en paralelo. No cambia servicios ni datos activos. Siguiente: versionar la identidad del tensor/escalador corregido en el entrenador, probar rechazo de checkpoints del contrato anterior y repetir E0/E1 contra el mismo calendario antes de la calificación multisemilla. No se ha probado si el cambio mejora el retorno.
