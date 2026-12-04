# 555. Valor neto de cerrar una orden frente a mantenerla

Contraste retrospectivo no gobernante. Reutilizar el panel, costes, turnos,
salidas pasivas, unidades, particiones cronologicas purgadas y pesos por
turno de 554. No puntuar 2024. Ningun cambio al controlador ni al predictor.
R = unidades * abs(precio de entrada ejecutado - SL original), conocido al
abrir; no es el saldo ni el PnL finalmente realizado en el stop.
y = (neto de cerrar en el turno - neto de HOLD hasta SL/TP/calendario)/R.
El futuro solo establece la etiqueta. Una salida por posicion, sin reinversion.

Principal: Ridge lineal con intercepto, alpha=1, variables de estado de 554
estandarizadas en fit. Secundario: mismas variables + ocho pronosticos.
Control de ajuste: media constante de y en fit. Control de politica:
HOLD y primeras salidas archivadas del clasificador de estado calibrado de 554.
Evaluar RMSE y MAE por turno en R, y USD pareados por orden, incluidas
las ordenes sin turno. No optimizar hiperparametros. Solucion directa Ridge,
sin epocas, paciencia ni scheduler.

Politica directa: primer valor estrictamente positivo. Variante con margen:
umbrales 0, percentiles 50/55/.../95 de valores ajustados en fit truncados
a cero, y abstencion total. Maximizar USD en el ultimo trimestre anterior,
desempatar por el mayor umbral. Modelo congelado tras fit. Publicar ambos.
Intervalos descriptivos con las mismas semanas, remuestreo, pesos y semilla
de 554. No confundir valor vs HOLD con retorno de cuenta ni con valor optimo
de cerrar ahora vs poder decidir de nuevo mas adelante.
