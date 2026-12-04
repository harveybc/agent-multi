# 562. ¿El TP proyectado por unidad de coste distingue buenas aperturas?

**No como filtro de reentrada.** En la cuenta libre F, para EURUSD 2021-23,
el cociente no ordenó de forma fiable el neto individual. El TP es la distancia
proyectada por el abridor, no una esperanza de beneficio: no incorpora la
probabilidad de llegar al TP antes del SL o de un cierre anticipado.

| Entradas F | N | Spearman neto (IC 95% por semanas) | AUC de ganar | Neto Q1 | Neto Q4 | Coste estimado / real |
|---|---:|---:|---:|---:|---:|---:|
| Adicionales | 702 | -0,010 [-0,082; +0,063] | 0,508 | -1,74 | -0,37 | 1,70 / 1,87 |
| Comunes con HOLD | 1.153 | -0,002 [-0,060; +0,057] | 0,511 | -3,36 | +1,72 | 1,52 / 1,66 |

Neto y coste en pips por EUR, media con igual peso por operación, no retorno
de cuenta ni media ponderada por volumen de 561. Q1 y Q4 son los cuartiles
inferior y superior *dentro de cada año y grupo*. Q4 superó en media a Q1 en
las seis comparaciones, pero en las adicionales su neto por año fue -0,70,
+1,61 y -1,68. Los grupos intermedios tampoco muestran un orden consistente.
No se simularon las órdenes que habría permitido quitar una entrada.

Quitar el denominador dio correlaciones -0,002 (adicionales) y -0,022
(comunes). Reservar financiación adversa hasta el horizonte o corte semanal
dio -0,042 y -0,017. Ninguna variante justifica elegir un umbral aquí.
Siguiente diagnóstico: separar distancia proyectada de probabilidad de primer
toque; contrastar cronológicamente si SL/TP y tiempo disponible discriminan
el resultado de apertura, y si la predicción estacional añade algo al control.

**Trazabilidad.** [Protocolo previo](PROTOCOL.md), [resumen anual](summary.csv),
[24 cuartiles](quartiles.csv), [registro por operación](fills.csv.gz).
En las 1.855 entradas se comprobó la coincidencia del reloj de disponibilidad,
dirección, horizonte, tamaño relativo y distancias de SL/TP con el libro de
560. Las 702 exclusivas se reconciliaron además con el neto por unidad de
561. Sin reentrenamiento, sin cambiar órdenes y sin evaluar 2024.

```sh
OPENBLAS_NUM_THREADS=1 python -m tools.role562_entry_cost_rank <role459-src> <market> <recipe.json> <role477-folds>
```
