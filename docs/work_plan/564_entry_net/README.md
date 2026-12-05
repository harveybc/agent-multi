# 564. Estimar directamente el neto de la apertura

**Decisión: no probar un filtro de cuenta con estos estimadores.** El objetivo
fue el neto del libro F con su cierre efectivo y todos sus costes, en pips por
operación, no el resultado hipotético de mantener hasta TP/SL. Se puntuaron
exactamente las 1.855 aperturas y las mismas entradas de modelo que en 563.
En esta prueba la frecuencia histórica se sustituye por el **neto medio** de
las aperturas anteriores. Se verificó su disponibilidad usando la barra de
salida efectiva, no el reloj de resolución del contrafactual HOLD.

| Evaluación 2021–23 | RMSE (pips) | MAE (pips) | Neto estimado > 0 | Neto real medio de esas órdenes |
|---|---:|---:|---:|---:|
| Media histórica | 21,87 | 17,72 | 0 | No aplica |
| Barreras y reloj | 22,06 | 17,81 | 37 | -3,51 pips |
| Barreras, reloj y estacional | 22,08 | 17,89 | 493 | -1,87 pips |

Error cuadrático medio adicional del modelo de barreras frente al control:
**+8,43 pips²**, IC semanal descriptivo del 95% **[+4,86; +12,06]**. Añadir el
estacional cambió ese error en +0,69 [-7,32; +8,97]. El control es una
predicción constante dentro de cada año, no una política rentable.

| Reentradas (barreras) | N | Spearman con neto | Estimación positiva | Neto real de esas órdenes |
|---|---:|---:|---:|---:|
| 2021 | 92 | -0,045 | 10 | -3,54 pips |
| 2022 | 250 | -0,099 | 0 | No aplica |
| 2023 | 360 | +0,006 | 0 | No aplica |

El brazo con estacional señaló 226 de las 702 adicionales como positivas;
perdieron 2,82 pips de media. No se cumple ninguno de los tres criterios
previos para justificar un filtro secuencial. Seleccionar fills archivados
no reproduce las nuevas oportunidades que existirían al liberar la ranura.

**Control sin 2020.** En el análisis principal se ajustó con 415, 887 y 1.517
órdenes anteriores respectivamente; las primeras 415 tenían otro cerrador.
Al usar sólo F para ajustar (472 y 1.102 órdenes) y evaluar 2022/23 (1.383
órdenes), RMSE 22,32 / 22,33 / 22,47 para los tres brazos, diferencia primaria
+0,50 pips² [-2,07; +3,30]. No se demuestra mejora; tampoco se atribuye toda
la diferencia a la política de 2020. Esto descarta el filtro propuesto, no
todas las señales de apertura posibles.

[Protocolo](PROTOCOL.md) · [Métricas por grupo y año](metrics.csv) ·
[Diferencias pareadas](paired.csv) · [Predicciones por operación](fills.csv.gz) ·
[Parámetros ajustados](models.json).

```sh
OPENBLAS_NUM_THREADS=1 python -m tools.role564_entry_net <role459-src> <market> <recipe.json> <role477-folds>
```
