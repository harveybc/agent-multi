# 503. Contraste de etiquetas para especialistas de apertura

Protocolo antes de ejecutar: usar únicamente los estados planos ejecutables en ambas direcciones de 502, uniendo por semana y fila a la representación congelada de 490. Verificar hash del panel, identidad de las acciones y los dos resultados de cuenta contra 489/490. Ajustar con 2020–22; comparar en 2023, sin usar ese año en los ajustes. No es un año nuevo para el actor que produjo las representaciones.

Para cada etiqueta (neto local o ventaja de saldo final sobre NOP) y semilla (7, 19, 41), entrenar dos ExtraTrees independientes, uno por dirección: 128 árboles, mínimo 8 estados por hoja, todas las entradas, sin búsqueda. Decidir con el mayor de [0, predicción BUY, predicción SELL]; empates a favor de la primera opción en ese orden. Misma receta y partición en ambos brazos. Esto entrena los especialistas de lectura, no el encoder ni el SAC. No hay épocas, paciencia ni LR para estos árboles.

Puntuar únicamente por ventaja REAL de cuenta sobre NOP del primer tick, siguiendo después al actor congelado. Agregar primero dentro de semana y luego con igual peso por semana. Segundo control: esperanza exacta de permutar acciones entre los mismos estados de cada semana conservando sus números de BUY, SELL y NOP; es una referencia retrospectiva de selección, no una política que conozca la actividad semanal futura. Comparar también las etiquetas de manera pareada por semana y semilla. Intervalos descriptivos: 5.000 remuestreos de semanas, promedio de las tres semillas antes del remuestreo. Las semillas no son mercados independientes.

Para justificar un ensayo de cuenta secuencial posterior, exigir actividad BUY y SELL y ventaja 2023 positiva contra ambos controles en las tres semillas, con límite inferior del intervalo medio mayor que cero en ambas comparaciones. Aunque pase esto, no se califican floating, DEAP ni demo. Sin búsquedas adicionales en este año.

## Resultado: ningún brazo califica

12 ajustes independientes (2 etiquetas × 2 direcciones × 3 semillas), 416 valores de representación congelada por estado. Scikit-learn 1.5.1, CPU. Ajuste: 1.052 estados de 110 semanas; monitor: 349 de 39 semanas. Ambos brazos usan exactamente esos mismos estados, no nuevos recorridos del mercado. Cada cuenta del replay original empieza la semana con 10.000 USD. La tabla expresa USD de ventaja por decisión, dando igual peso a cada semana y luego a cada semilla; no es PnL acumulable de una cuenta.

| Etiqueta | Ajuste vs esperar | 2023 vs esperar [95 %] | 2023 vs igual actividad [95 %] | BUY / SELL / NOP en 2023 según semilla (7; 19; 41) |
|---|---:|---:|---:|---|
| Neto local de la operación | +30,75 | −3,30 [−6,71; +0,23] | +0,25 [−2,35; +2,86] | 103/93/153; 105/100/144; 94/95/160 |
| Ventaja de cuenta sobre esperar | +31,62 | −4,11 [−7,58; −0,49] | −0,40 [−2,83; +2,09] | 95/89/165; 84/95/170; 89/97/163 |

Cambiar la etiqueta sí modificó la acción en 84, 92 y 96 de los 349 estados según semilla. No mejoró el desempeño posterior: diferencia pareada de ventaja de cuenta menos local **−0,81 USD** [−2,02; +0,42] frente a esperar. Ambos especialistas actúan en ambas direcciones, así que el resultado no es atribuible a que siempre eligieran NOP o un solo lado. Tampoco permite distinguir entre escasez de estados independientes, calidad de la representación y cambio de régimen. No justifica un replay secuencial ni usar estos especialistas como evaluador de fase 2.

Verificación independiente: reconstruir los netos de las decisiones posteriores desde las dos ramas de 502. La media de todos los desplazamientos circulares del vector de acciones dentro de cada semana conserva la mezcla exacta y coincide con la expectativa del control hasta 3,6e-15 USD. Los intervalos son descriptivos y no corrigen la dependencia entre semanas ni el historial de experimentación sobre esos años.

[Por semilla](by_seed.csv), [por semana](weekly.csv), [intervalos pareados](intervals.csv), [puntuaciones y acciones por estado](decisions.csv.gz), [entrenamiento y cálculo de controles](../../../tools/role503_open_label_contrast.py).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python tools/role503_open_label_contrast.py \
  /var/tmp/critic490/panel.npz /var/tmp/critic489/weeks docs/work_plan/503_open_label_contrast
```
