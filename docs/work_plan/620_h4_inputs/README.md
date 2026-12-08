# 620. Primer fold H4: reloj real, etiquetas y ruta de gradientes

**Testigo CPU, no calificacion B0.** [Contrato](../618_weekly_qualification/README.md);
[panel corregido](../619_pit_inputs/README.md). Sin trading en vivo, optimizacion, SAC,
entrenamiento semanal ni seleccion por retornos del monitor.

| Requisito | Ejecucion | Evidencia |
|---|---|---|
| Misma poblacion | Ejecutar el cargador del padre de 120, respetar DIFF, calentamiento y slots; proyectar las 61 corregidas sin anadir ventanas. Reajustar el escalador en 2020-2023, nunca en monitor. | [Manifiesto](MANIFEST.json): 24.026 ventanas FIT, 6.162 monitor; hashes separados de tiempos, slots y tensor float32. |
| Etiquetas maduras | En los 16 archivos de TRAIN, mapear por UTC las decisiones, origen de entrada y vencimiento conservador de sesion. Requerir origen <= decision <= vencimiento < fin de split. Conservar ambos signos por rol y horizonte. | Mismo manifiesto. No usar el indice local de la antigua cache como indice del nuevo tensor. |
| Riesgo | Comparar hash e identidad del perfil de ZigZag 126 con la tabla consumida al abrir. Perfil ajustado en [2020-01-01,2024-01-01), ocho combinaciones lado/horizonte; disponible por intervalo de datos para el monitor, no certificado como una tabla conocida en 2016. | [Paridad del replay](REPLAY.json), patrimonio y costes del motor nativo. No se optimizaron los ocho perfiles. |
| Replay independiente de la cache de etiquetas | Control 2023/3 h: igualdad exacta de identidad temporal, geometria y valores float32 de los cuatro roles, antes de generar 2024. Cuatro procesos CPU reproducen 3/6/12/24 h sobre el monitor [2024-01-01,2024-12-30). | Mismo recibo. Este test no es una auditoria independiente de las reglas del propio motor. |
| Red completa | Un experto nuevo por rol, AdamW 3e-4, wd 0,001; lote de 512 con 32 ejemplos por anio y horizonte. BCE en ventajas netas binarias. Mismo encoder temporal y atencion causal del actor, cabeza de clasificacion con ocho unidades y mezcla trilineal externa para los cierres. | [Gradientes y cambios por grupo](GRADIENTS.json). Sin cargar pesos aprendidos ni la matriz congelada. Una actualizacion de diagnostico por rol; no hay epoca completa ni checkpoint de politica. |

| Rol | Etiquetas FIT | Ticks de decision distintos FIT | Etiquetas monitor |
|---|---:|---:|---:|
| OPEN_BUY | 76.196 | 19.049 | 19.556 |
| OPEN_SELL | 76.196 | 19.049 | 19.556 |
| CLOSE_BUY | 569.834 | 18.392 | 205.679 |
| CLOSE_SELL | 583.453 | 18.416 | 217.776 |

Son contrafactuales solapados, no operaciones de una cuenta ni muestras independientes.
Los archivos historicos de entrenamiento se generaron por anualidad y ya excluyen
casos de frontera: cero descartes adicionales en el corte FIT no significa cero censura.
La fuente del perfil acredita un periodo de ajuste, no una fecha historica de publicacion.
En particular el reloj padre conserva dependencias de disponibilidad de entradas que no van a la red.

**Reproduccion:** `bash tools/run_role620_h4_audit.sh <panel-619> <directorio-nuevo>`.
El script ejecuta los tests y el manifiesto, comprueba los cuatro caminos de gradientes,
verifica un control de replay y genera las cuatro tablas de monitor. Un error impide
pasar al paso siguiente. Los diagnosticos no despachan entrenamientos.

**Pendiente para B0:** cerrar la disponibilidad historica del reloj padre y las
pruebas de perturbacion de etiquetas/tablas; integrar estos tensores y etiquetas
en el entrenador completo. Ensayar restauracion del campeon local (incluido Adam),
parada sin campeon y reanudacion exacta; cronometrar una epoca completa con ambas
cuentas y registros. Solo despues ejecutar las semillas 7/19/43 y revisar sus
mesetas. H8, F/W/C y ganancias operativas no se evaluaron.
