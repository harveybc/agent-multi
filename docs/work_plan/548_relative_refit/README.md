# 548. Menor desplazamiento del encoder, sin ventaja en el margen económico

[Protocolo anterior a la corrida](PROTOCOL.md), `7dde59f7`. USDJPY H6, una
pareja de refits de la red completa, inicialización común encoder 532/7 y
cabeza cero. Ningún cambio de ventana, filas, etiquetas ni costes. Las 17
conversiones se aplicaron antes del z expansivo; las otras 49 entradas quedaron
idénticas al control. Un replay sin datos de 2022 reprodujo las transformaciones
de 2021. No se evaluó 2023 ni se simuló una cuenta.

| Predictor | MAE TRAIN medio (5.600, 2018–21) | MAE BUY 2022 | MAE SELL 2022 | MAE medio 2022 (1.404) |
|---|---:|---:|---:|---:|
| Mediana de TRAIN | 0,711191 | 1,376146 | 1,376762 | 1,376454 |
| Refit con entradas originales | 0,710561 | 1,376029 | 1,376546 | 1,376287 |
| Refit con entradas relativas | 0,710569 | 1,376968 | 1,377580 | 1,377274 |
| 544, referencia histórica: cabeza LAD y encoder fijo | 0,675073 | 2,286267 | 2,220365 | 2,253316 |

MAE en unidades de desviación TRAIN del objetivo por lado, menor es mejor.
Relativo menos original: BUY +0,000939 (IC semanal 95 % [−0,000210; +0,002107])
y SELL +0,001034 [−0,000156; +0,002272]. Frente a mediana: BUY +0,000822
[−0,001803; +0,003681], SELL +0,000818 [−0,002113; +0,004007].
Los cuatro estimadores puntuales van en sentido contrario al de promoción;
ninguno establece un deterioro estadísticamente claro. Los dos refits quedaron
muy cerca de la mediana. Superar a 544 no acredita el cambio de unidades: el
control con unidades originales también lo supera.

**El cambio de rango sí ocurrió.** Por ventana y contra los extremos de cada
slot en TRAIN: SMA200 1.347→93; EMA200 1.347→141; residuo EMD 1.346→135;
fracdiff d=0,4 1.075→84. Como comprobación descriptiva adicional tras el ajuste,
en la salida del encoder de cada campeón (sin rotar) las ventanas con alguna
violación bajaron de 1.012/1.404 a 349/1.404. La fracción de coordenadas fuera
bajó de 4,56 % a 1,75 %. Esto separa dos resultados: modificar la distribución
observable no implica mejorar la predicción económica.

**Entrenamiento.** 179 épocas en ambos brazos, campeón 1 en ambos, parada
por paciencia 80 a partir de la época 100. LR 3e−4, reducciones /5 con
restauración de campeón y momentos en 39, 59, 79 y 99; LR final 4,8e−7.
Hubo actualización en los cuatro extractores, fusión, atención, núcleo y
cabeza. Se reprodujeron las 14.008 predicciones por brazo desde los pesos
guardados. El encoder inicial venía de entradas originales; esto prueba el
refit desde ese punto común, no todas las inicializaciones ni todos los
objetivos posibles. El monitor eligió el campeón; no es test independiente.

**Decisión:** no promover el relativo, no cambiar el proveedor, no abrir
floating ni DEAP por este resultado. Antes de gastar en otro ajuste del
encoder, separar la capacidad de aprender márgenes H6 de la de transferirlos:
contraste temporal dentro de TRAIN con una referencia constante y un control
positivo causal, sin elegir variantes según el monitor 2022.

[Curvas por época](curves.png) · [MAE](scores.csv) · [intervalos](contrasts.csv)
· [rangos de entrada](range.csv) · [salida del encoder](embedding.csv)
· [pesos e historial original](original/) · [pesos e historial relativo](relative/)
· [cómo reproducir](REPLAY.md).
