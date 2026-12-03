# 547. Reconciliar precio, reloj y normalización sin entrenar

Usar sólo barras hasta fin de 2022; conservar las 7004 ventanas de 546.
Comprobar hash del parquet fuente, array, productores y constructor frente
a los recibos de 508. Reconstruir las 66 columnas desde OHLC históricos con
los productores fijados, luego la máscara temporal y z expansivo anterior a
la fila, mínimo 2000 observaciones. Comparar timestamps nominales, cierres
físicos UTC y los 13 slots de cada ventana; exigir igualdad de los float32
con el NPZ. Contrastar los z con otra implementación (tolerancia absoluta
1e-5) y la salida del productor con y sin el sufijo de 2022 en las ventanas
de 2021. Documentar si los parámetros de la receta son una segunda escala.

Reloj externo: sobre los orígenes 2021 y 2022 comparar el cuerpo de vela
original con el cuerpo bid del archivo de referencia sellado en 508, a la
hora de apertura corregida y a ±1 hora, en filas comunes. Separar cobertura
de correlación: exigir cobertura >=95 %, correlación >0,97 y ventaja >0,20
sobre ambos controles por año. No confundir dos fuentes con precios idénticos.
Comparar, contra extremos 2018–21 por slot, el close sin normalizar y los
indicadores principales antes/después del z en las mismas ventanas 2022.
Si falla una comprobación, informar la capa, sin ajustar la hora ni el umbral
para que pase. No consultar objetivos ni simular una cuenta.
