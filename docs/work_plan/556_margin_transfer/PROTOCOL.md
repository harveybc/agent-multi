# 556. Transferencia del margen con regresores congelados

Recuperar los seis pesos, escaladores y margenes de 555; no ajustar nada.
Reconciliar puntuaciones y primeras salidas de evaluacion y USD de ambos
periodos con 555. Mismos folds, costes, fills, unidades y purga. Una fila
por apertura, incluidas las sin turno. El brazo principal es estado.

Usar tres bandas: HOLD (delta cero), primer cruce hasta la mediana de las
puntuaciones de primer cruce en calibracion, primer cruce superior a esa
mediana. No son umbrales operativos nuevos. Comparar el trimestre y el
ano en USD y R por apertura, no comparar sumas de ventanas desiguales.
Para cada banda con soporte comun usar descomposicion simetrica exacta:
mezcla = cambio de frecuencia por promedio de las medias; dentro de banda =
frecuencia media por cambio de media. Si falta soporte reportar su aporte
aparte, no imputar medias. Publicar tamanos, puntuaciones, aciertos,
resultados semanales y distribuciones. No interpretar una diferencia dentro
de una banda como causal ni la calibracion seleccionada como estimador
insesgado; no entrenar ni escoger una nueva politica.
