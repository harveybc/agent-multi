# 563. ¿Se puede anticipar el TP desde la apertura?

Sí para el primer toque, no como filtro demostrado de beneficio. El control
con distancias al SL/TP desde el precio ejecutable (bid en compra, ask en
venta), normalizadas por ATR anterior, y horas hasta cierre forzoso, mejoró el
Brier frente a la frecuencia histórica en los tres años. Añadir las ocho
predicciones estacionales no aportó una mejora reproducible. Las barreras del
control también proceden del abridor estacional: no es una ablación de toda
la estrategia estacional.

| Año | Ajuste previo | Aperturas | TP primero | Brier frecuencia | Brier barreras | Brier + estacional | AUC TP, barreras | AUC ganancia neta, barreras |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 415 | 472 | 127 | 0,1967 | 0,1841 | 0,1854 | 0,677 | 0,505 |
| 2022 | 887 | 630 | 175 | 0,2008 | 0,1849 | 0,1879 | 0,684 | 0,502 |
| 2023 | 1.517 | 753 | 232 | 0,2146 | 0,1998 | 0,1996 | 0,655 | 0,509 |

De 1.855 posiciones mantenidas hipotéticamente hasta barrera/calendario, 534
llegaron primero a TP, 1.131 a SL (7 velas tocaron ambas barreras) y 190 al
cierre forzoso. Estos últimos no se eliminaron. El resultado económico es en
cambio el neto realmente registrado en la simulación F con su cierre temprano.
Se cotejó el neto y la pertenencia a grupo con 562 para todas las entradas;
las 1.153 comunes también reprodujeron vela, razón y neto por unidad de HOLD.

**Contraste primario.** Diferencia Brier estacional menos barreras +0,00128,
IC descriptivo semanal del 95% [-0,00101; +0,00366]; menor es mejor. Comunes:
-0,00014 [-0,00241; +0,00217]. Adicionales: +0,00360 [-0,00065; +0,00844].
En las adicionales el AUC para tocar TP cayó de 0,687 a 0,670; para ganar
dinero fue 0,502 y 0,500. No aplicar umbral ni modificar la cuenta.

**Límite y siguiente paso.** Una probabilidad de TP alto no expresa cuánto se
gana al acertar, cuánto se pierde al fallar ni el neto bajo el cierre efectivo.
Contrastar directamente el valor neto por unidad de abrir frente a no abrir
(cero inmediato) sobre estos mismos fills, con la misma separación temporal y
un control de media histórica. No confundir este diagnóstico con el valor de
reservar la ranura, que necesita simulación secuencial.

[Protocolo previo](PROTOCOL.md) · [Métricas por año y grupo](metrics.csv) ·
[Diferencias pareadas](paired.csv) · [Predicciones y etiquetas](fills.csv.gz) ·
[Coeficientes y cortes de entrenamiento](models.json).

```sh
OPENBLAS_NUM_THREADS=1 python -m tools.role563_entry_first_touch <role459-src> <market> <recipe.json> <role477-folds>
```
