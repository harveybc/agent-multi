# 546. Localización del desplazamiento del encoder congelado

Sin etiquetas económicas para definir distancias. Mismas 7004 ventanas, checkpoint
7/66, en evaluación CPU. Observar los 13 pasos sin promediarlos previamente:
entradas y salidas por rama, fusión activada con offset, post-fusión, bloques del
núcleo y embedding final escalado. Verificar el hash exacto de 541 al final.
Por coordenada (canal, posición) fijar mínimo, máximo y desviación poblacional
en la referencia. Por ventana: alguna salida estricta de rango, fracción de
coordenadas fuera, y RMS del exceso de distancia al extremo más próximo en
unidades de desviación de referencia (excluir constantes solo de RMS y
reportar violaciones de constantes). No inferir amplificación comparando tasas
brutas de módulos con dimensiones distintas.

Comparación primaria: misma referencia 2018–20 para 2021 (control temporal
interno, no test independiente del encoder) y 2022. Por módulo contrastar
tasas y severidad en ambos años. IC descriptivo del cambio en tasa mediante
10000 remuestreos de semanas UTC enteras independientes por año, semilla 546,
medias ponderadas por ventanas. Rangos de TRAIN completo 2018–21 en 2022 como
segundo análisis, con paridad del indicador final no rotado de 545. Reportar
frecuencia por columna de entrada, por módulo y solapamiento de la primera
violación por ventana hasta el núcleo. No recortar, seleccionar, reentrenar
ni acceder a 2023. Diagnóstico observacional: localización no es causalidad.
