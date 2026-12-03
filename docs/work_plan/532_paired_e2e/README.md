# 532. Reentrenar el encoder no acredita la retirada de technical.return_1

**Mantener 66 como referencia de USDJPY H6.** La variante de 65 sí aprende y mejora el MAE de tres de los cinco pares en 2021-S1. No pasa la prueba de no inferioridad que se [selló antes de entrenar](PROTOCOL.md) (9362af4a). Mide el incremento estacional en unidades de precio, no P&L.

| Semilla emparejada | Campeón 66 / 65 (época) | MAE 66 en 2021-S1 | MAE 65 | Delta 65 − 66 |
|---:|---:|---:|---:|---:|
| 7 | 4 / 4 | 0,098804 | 0,098897 | +0,000093 |
| 31 | 9 / 9 | 0,097528 | 0,097474 | −0,000053 |
| 71 | 18 / 18 | 0,100678 | 0,100609 | −0,000068 |
| 123 | 13 / 13 | 0,105699 | 0,105511 | −0,000188 |
| 251 | 20 / 101 | 0,099680 | 0,101313 | +0,001634 |
| **Media de pérdidas** | | **0,100478** | **0,100761** | **+0,000283** |

**Decisión por criterios.** En 1.084 orígenes comunes, persistencia tuvo MAE 0,104585. 4/5 en cada brazo la superan (excepción: 123 en ambos). El delta medio MAE fue +0,00028327, con intervalo semanal descriptivo 95 % [+0,00011253; +0,00046887], por encima del margen +0,000100. Para el coste de signo, delta +0,00015073, intervalo [−0,00003393; +0,00034220]: tampoco se descarta un deterioro mayor al margen. El bootstrap remuestrea semanas preservando los cinco pares en cada origen, no modela la incertidumbre de nuevas inicializaciones. El efecto promedio está muy influido por 251; no descartar esa semilla ni afirmar que 65 siempre es peor.

**Entrenamiento.** 5.504 ventanas de ajuste, 1.104 de monitor; ninguna ventana de evaluación se usó para gradientes o parada. Se comprobaron las coordenadas comunes de los pesos iniciales en cada par y los órdenes de lote. Las cuatro ramas, fusión, atención, núcleo y cabeza tuvieron gradiente y actualización real. Cambiaron los 69 tensores entrenables en cada campeón (8.275 parámetros en 66 y 8.267 en 65). Se conservaron el log-retorno, la ventana de 13 observaciones y el offset de fusión. Nueve corridas pararon en la época 179 y una en la 181, todas por paciencia con cuatro reducciones de LR. En nueve de diez, el campeón se eligió entre épocas 4 y 20. En 251/65 el monitor sí mejoró más tarde (época 101) pero el MAE posterior fue peor que en su pareja de 66. No hay demostración de convergencia estable; tampoco se paró tras las primeras épocas.

**Comprobación independiente.** Recarga de cada campeón en CPU: de 1.864 filas de sesión, 1.240 con entrada admisible y 1.084 puntuables. Máxima diferencia CPU/GPU en cualquier predicción: 0,0000018911 (tolerancia 0,000002). La evaluación archivada se hizo después de entrenar los diez modelos. No escoger semilla por ese semestre ni recalibrar. El próximo contraste útil es puntuar las cinco cabezas congeladas de 525 en *estas mismas filas* para comparar el procedimiento completo congelado con el de extremo a extremo, sin otro entrenamiento. No sería una ablación pura de gradiente porque las inicializaciones también difieren.

[Reproducción](REPRODUCE.md), [MAE, campeones y tasas por semilla](scores.csv), [curvas por época con LR y paciencia](epochs.csv.gz), [controles de gradientes](gradients.csv), [predicciones pareadas](predictions.csv.gz), [intervalos y decisión](decision.json), [recibo de recarga y hashes](cold_replay.json). Pesos y gráficos por semilla y brazo en las carpetas, por ejemplo [251/65](251_65/epochs.png) y [251/66](251_66/epochs.png).
