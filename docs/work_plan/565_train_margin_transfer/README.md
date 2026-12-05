# 565. El ajuste del margen H6 no se transfiere dentro de TRAIN

Retoma el diagnóstico abierto en [548](../548_relative_refit/README.md), no
los filtros cerrados de EURUSD. Sobre las 5.600 ventanas USDJPY H6 de 2018–21,
se ajustó una cabeza lineal de error absoluto por lado. Los 16 componentes
principales se obtuvieron de la ventana original completa (13 x 66) sólo con
filas anteriores a cada corte. Se añadió el último retorno como canal explícito.
El control constante usa la mediana histórica de cada lado en cada ajuste.
Objetivo: margen BUY o SELL realizado a seis horas, bid/ask y escenario de
comisión de 0,80 pb ya incluidos. No se evaluaron retornos de una cuenta.

| Año posterior | Filas ajuste / evaluación | MAE ajuste modelo / mediana (pb) | MAE posterior modelo / mediana (pb) |
|---|---:|---:|---:|
| 2019 | 1.425 / 1.376 | 16,15 / 16,59 | 14,34 / 13,98 |
| 2020 | 2.801 / 1.379 | 15,09 / 15,31 | 16,68 / 16,31 |
| 2021 | 4.180 / 1.420 | 15,45 / 15,63 | 14,05 / 13,67 |

Cada celda promedia BUY y SELL. En cada uno de los seis pares año/lado la
cabeza supera la mediana en ajuste y pierde fuera. En las 4.175 ventanas
posteriores, exceso de MAE normalizado **+0,01741**; IC semanal estratificado
95 % **[+0,00797; +0,02692]**. Positivo es peor. El control causal lineal
plantado tuvo MAE posterior máximo **9,13e-15 pb**. Se verificaron los
certificados del solucionador y el hash del tensor original archivado en 548.

**Alcance.** En esta representación y con esta cabeza, ajustar mejor no
significa transferir mejor. No es un artefacto exclusivo del monitor 2022
ni una demostración de que más historia o cualquier otro modelo sean inútiles.
El control plantado prueba la mecánica ante una relación conocida, no la
existencia de señal económica real. Las 66 columnas proceden de una selección
ya realizada: no se afirma que cada prefijo las hubiera seleccionado de cero.
No promover ni buscar otros hiperparámetros en estos tres años. Antes de
estudiar otro cambio de arquitectura, el contraste informativo es comprobar
si la mejora **en ajuste** supera la que logra el mismo procedimiento con
etiquetas desplazadas por bloques temporales; conservar juntos BUY y SELL.

[Protocolo previo](PROTOCOL.md) · [MAE por lado](scores.csv) ·
[Intervalo y certificados](result.json) · [Predicciones por fecha](forward.csv.gz).
Reproducción con el tensor de 548:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m tools.role565_train_margin_transfer /var/tmp/role548-paired-f32.npz
```
