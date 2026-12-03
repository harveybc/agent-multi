# 545. ¿Se concentra el exceso de error fuera del soporte observado?

Análisis descriptivo de 544. Mismos pesos, dos márgenes, TRAIN 2018–21 y monitor 2022.
Sin ajuste, cambio de ventana, estrategia ni uso de 2023. Usar las 208 coordenadas
SVD centradas y blanqueadas de TRAIN ya guardadas. El rango observado de cada
coordenada es su mínimo y máximo TRAIN (incluidos). No es el soporte probabilístico
conjunto. Medir también la salida de rango en las activaciones sin rotar.

Primario: por origen, exceso = MAE normalizado LAD menos MAE de la mediana TRAIN,
promediado entre BUY y SELL. Comparar ventanas 2022 con alguna coordenada SVD fuera
de rango frente a ninguna. Informar tamaño, MAE, exceso, parte del exceso neto,
y diferencia de medias entre grupos con IC descriptivo por semana UTC (10.000
remuestreos, semilla 545; ponderación por ventana). Si un grupo está vacío, el
contraste no es estimable; con menos de cinco semanas por grupo no interpretar IC.
No confundir más masa de error por tener más ventanas con mayor error por ventana.

Secundario prefijado incluso si se satura la medida primaria: distancia radial RMS
de las coordenadas blanqueadas, fracción de monitor sobre p95 TRAIN, y contraste
entre el cuarto superior de distancia en 2022 y el resto (p75 de distancias sin
etiquetas; no es un umbral operativo). Desglosar por lado. Atribución mecánica:
saturar únicamente coordenadas fuera del mínimo/máximo TRAIN y aplicar el mismo
intercepto y pesos; reportar MAE y cambio, no adoptar el recorte. Guardar por
dirección SVD sus límites, frecuencia de salida y desplazamiento absoluto medio
de cada pronóstico debido al recorte, sin sumar absolutos como si fueran errores.
