# 560. Cuenta cronologica del cerrador congelado

Usar exclusivamente el modelo de estado, escalado y margen de cada ano
de 555. EURUSD 2021-2023, sin reentrenar ni optimizar. USD 10.000 al inicio
de cada cuenta anual, sizing sobre saldo actual, calendario y ejecucion de
550, una sola posicion, sin reapertura en la misma barra de salida. No usar
etiquetas como informes. Mantener el requisito de informe real disponible
para activar el cerrador aunque sus cuatro campos sean de estado.

H: mantener a SL/TP/calendario. F: misma entrada, nuevo cierre y ranura
reutilizable. B: mismo cierre que F pero entrada limitada a los origenes
de H; B-H y F-B separan cierre de reutilizacion, ambas con capitalizacion.
Reconciliar H con 551, el controlador con los primeros cruces archivados
en 555/556 en las aperturas comunes, y cada volumen y neto con el libro.
Publicar saldo, retorno, DD de equity al cierre de barra, actividad por
lado/aciertos y entradas anadidas o desplazadas. Diferenciar mejorar frente
a HOLD de ganar dinero; sin inferencia prospectiva ni promocion automatica.
