# 527. Una ablación pareada antes de otra ida y vuelta

Se fija la primera columna de la receta 523, `technical.return_1`, sin buscar un ganador entre las 66 entradas. Cinco cabezas 525 congeladas (7, 31, 71, 123 y 251), el mismo encoder compacto, escalas y filas de 525. H2 2019 (1.080) es el corte de selección primario; H1 (1.104), usado en early stopping, es un diagnóstico separado. No usar 2020, ajustar parámetros ni ejecutar órdenes.

Tres inferencias por ventana y cabeza: original, máscara vacía por el mismo camino de copiado, y solo el retorno de un paso a cero en los 13 lags del tensor ya normalizado. El resto debe seguir idéntico, incluido el log-retorno. Exigir paridad del original con 525 (error absoluto máximo 2e-7), predicciones idénticas bit a bit con máscara vacía y cambio efectivo del canal para interpretar el contraste.

Delta = MAE sin canal menos MAE intacto en exactamente las mismas filas (positivo favorece conservar). Publicar por cabeza y semestre, cambios de predicción y número de semanas con cada signo. No promediar pronósticos. Cuantificar incertidumbre temporal sobre la media de cinco diferencias de pérdida pareadas por origen: 10.000 remuestreos de grupos semanales UTC dentro de cada corte, semilla 527, ponderando por filas.

En H2: concordancia direccional si 5/5 coinciden estrictamente en el signo; robustez temporal solo si además el IC descriptivo 95 % excluye cero en ese sentido. Empate funcional si todas las predicciones del canal anulado son exactamente iguales al original. Con signos mixtos o incertidumbre temporal no resolver por votación ni declarar redundancia. No modificar el inventario de 66 entradas en esta prueba de sensibilidad; no es un floating completo ni un contraste de reentrenamiento.
