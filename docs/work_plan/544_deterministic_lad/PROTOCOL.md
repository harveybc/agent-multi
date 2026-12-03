# 544. Referencia lineal determinista

USDJPY H6, sin tocar 2023. Reutilizar data() y comprobaciones de hash de 541:
5600 filas TRAIN 2018-21, 1404 monitor 2022, encoder 7 fijo. Sin ventanas nuevas.
Dos salidas afines independientes; minimizar suma de residuos absolutos en TRAIN,
sin penalizacion ni eleccion por monitor. Centrar y reparametrizar por SVD de
TRAIN; conservar todo valor singular mayor que s_max * max(shape) * eps64.
Incluir intercepto. Normalizar cada objetivo con media y desviacion de TRAIN.

1. Plantar sobre z dos formas afines con pesos cos(0.41*j) y sin(0.73*j)
   divididos por sqrt(d), j=1..d, interceptos 0.37 y -0.21. Exigir MAE por
   salida <= 1e-5 en ambos cortes con el mismo ajustador que el caso real.
2. Ajustar BUY y SELL netos de 543. Verificar certificado primal-dual por
   salida (brecha absoluta media <= 1e-6, residuo dual medio maximo <= 1e-7).
3. Comparar MAE normalizado medio de ambas salidas por fecha frente a mediana
   y media constantes de TRAIN; reportar tambien el campeon neutro de 543.
   IC percentil pareado semanal UTC (lunes a domingo, 10000 remuestreos,
   semilla 544, ponderacion por filas). Solo recomendar confirmacion independiente
   si el extremo superior del delta LAD menos referencia es negativo frente a
   ambas constantes. No es una prueba de rentabilidad ni califica para trading.
