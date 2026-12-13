# 648: Memoria directa en los tres extractores puntuales

Diagnostico H4, no promocion. Ambas variantes entrenan desde cero sobre A
sin cuantizacion ni filtrado; lectura del ultimo slot y fusion de ancho 16
de la version minima 646. Misma mascara, etiquetas, geometria, cuatro roles,
semillas 7/19/43, FIT 2020-23, monitor 2024, simulador y selector.
Usar las mismas GPU por rol en ambos brazos; no comparar resultados economicos
de una GPU contra un control entrenado en otra.

| Pregunta | Control | Evidencia |
|---|---|---|
| Se aislo el acceso temporal? | point conserva la proyeccion 1x1. causal conserva todos los pesos y suma a esa proyeccion dos coeficientes temporales por cada par canal-filtro, sin bias, inicialmente cero. Solo inv.raw, inv.momentum e hilbert/log_close. | 128 parametros mas por especialista. Igualdad de pesos compartidos y salidas E0; ambos libros y las proyecciones deben coincidir al arrancar. El cambio incluye mas capacidad, no prueba que cualquier aumento de parametros sirva. |
| Es estrictamente causal y entrenable? | No mover el valor actual, alterar un lag permitido o todo el futuro. | Prueba de invariancia del prefijo y gradientes para los dos lags. Orden, cobertura, reinicio E1 y snapshots como en 646. |
| Mejora la generalizacion? | Comparar point y causal por semilla a igual epoca y frente a geometria sin mercado. | BCE/Brier por cerrador y cuenta nativa; meseta tardia y reproducibilidad 639 antes de interpretar el retorno. Un pico no elige arquitectura. |

Los lags son slots de la ventana (stride 2), no dos velas consecutivas.
No cambiar al mismo tiempo resolucion, Gray, suavizado ni seleccion de columnas.
Las pruebas por familia de codificacion y filtrado son posteriores.

Desde un checkout, ejecutar `bash tools/stage_role648.sh <raiz646> <salida648>`
una vez sobre un destino privado existente. Desde la copia src usar la CLI
del coordinador `tools.role645_campaign <salida648> <segundo-host> <raiz643>`;
el primer dispositivo es local. Repetir exactamente el comando recupera la
ultima epoca confirmada. No modificar la fuente de una corrida activa.

En paralelo, `python -m tools.role648_readout <salida648> <geometry.json-646>`
espera recibos de ambos brazos para E0/1/5/10/20/50 y cada semilla. Comprueba
el hash de cada checkpoint de cierre y mide la sensibilidad directa de los ocho
canales a cada lag por separado en 512 ventanas fijas de monitor. El control
puntual no debe cambiar. La BCE y el Brier comparados con geometria usan todas
las etiquetas del monitor, no solo esas 512 ventanas. Estos son diagnosticos;
no eligen hiperparametros ni reemplazan las metricas tardias de la cuenta.
