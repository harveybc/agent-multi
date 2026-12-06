# 583-584: mezcla fija por cobertura, USDJPY H6

Diagnostico de ventanas, no generador continuo ni autorizacion de SAC.
En las 24 semillas de 578 reconstruir el plan intacto y sus ternas. Sobre
las mismas 1.010 ventanas, asignar cuotas globales por restos mayores a
partir de las 1.891 ventanas historicas 2018-20 de 582. Conservar, sin
reordenar, una muestra uniforme de posiciones sinteticas realmente
interiores o entre ternas hasta sus cuotas. Asignar las dos clases restantes
aleatoriamente al resto de posiciones; tomar un bloque real completo de
clase y hora UTC de semana coincidentes. No usar el precio, la volatilidad
ni los pivotes reales de 2021 para seleccionar la fuente. No rellenar una
clase ausente. Las clases son propiedades retrospectivas de los donantes.

Brazos: generador original de 578; mezcla; misma mascara con bloques
reales sin condicionar por clase; control completamente real de 578.
Reproducir los W1 globales previos por semilla. Comparar W1 de los retornos
brutos H6 en pb, global y por hora/tercil de volatilidad propia anterior,
sobre celdas comunes, indicando cobertura. Menor es mejor. Reportar
medianas y contrastes pareados, no seleccionar la mejor semilla.

584 se despacha al terminar 583. Calcular diferencias de W1 global
mezcla menos cada control, por trimestre y con remuestreo de semanas UTC
completas (mismas semanas y mismos origenes para los cuatro brazos y
las 24 semillas). Estadistico: mediana de diferencias pareadas; 1.000
remuestreos. Intervalos descriptivos de este panel, no prueba en TEST.
No usar el remuestreo para cambiar pesos. No promocionar por un unico
promedio. Artefacto por origen solo en el estado local de la cola.

585, especificado despues de 584: reconstruir exactamente las ventanas
de 583 (incluidos ambos controles) y contrastar MFE y MAE de BUY y SELL,
desde la apertura H1 hasta la apertura H6, mirando maximos/minimos bid o
ask de las seis velas terminadas. Excluir maximo/minimo de la vela de
salida. Expresar en pb del punto de entrada, sin comision, con spread.
No son fills al minuto ni orden de primer toque. Reproducir los retornos
mid por origen de 583 antes de puntuar. Comparar W1 marginal por metrica
y semilla, sin imponer que esas cuatro distribuciones sean independientes.
