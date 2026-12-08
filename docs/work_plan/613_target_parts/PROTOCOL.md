# 613. Transferencia por componente de la ventaja

Sin entrenamiento, selección ni ajustes. Seis cabezales del paso 15.000
de 611; volver a emitir TRAIN y usar predicciones de validación de 612.
Cuenta estándar plana de 10.000 USD en las horas con ambos lados
ejecutables, mismo motor y continuación 7 hasta límite semanal. Separar
BUY/SELL, 16 trimestres de TRAIN y cuatro de 2024 por hora de origen. Como
sensibilidad, repetir en horas con la cuenta secuencial de 7 plana, pero
conservando los resultados de la cuenta estándar en ambos períodos.

Para cada lado, y = neto(abrir) − neto(esperar) = primera orden + posterior
(ambos como diferencias entre ramas). Por bloque: centrar la predicción
y dividir por su desviación poblacional. La media de su producto con
cada componente es la pendiente lineal en USD por +1 desviación del
puntaje, no una atribución causal ni una segunda predicción. Ambas deben
sumar la pendiente total. Publicar también correlación y RMSE total.
Resumir por período además de por bloque; no sumar correlaciones.

Contraste económico: cuando 7 espera y el cabezal abriría, medir media
predicha y las dos medias realizadas del lado elegido. No sumar ventanas
como cartera. Gates: identidad del encoder, cabezales y filas; reproducir
los seis RMSE TRAIN en su soporte de ajuste y las seis comparaciones de
aperturas adicionales en el panel estándar de 612. No puntuar 2025.
