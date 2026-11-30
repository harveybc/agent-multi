# 507. ¿Qué conocían realmente las ventanas H6?

Auditoría offline de las tres recetas Option 3 usadas en 506. Se examinaron todos sus orígenes emitidos en H2 2023, no sólo los trades admitidos por el filtro económico. Sin leer etiquetas, puntuar 2024, cambiar pesos o usar el retorno para elegir horas. EURUSD es Option 2 y no se certifica por extensión.

| Par | Entradas × pasos | Orígenes | Valores del tensor reproducidos exactamente | Orígenes fuera de sesión a hora efectiva | Fallos de extremo espectral con el productor original |
|---|---:|---:|---:|---:|---:|
| USDCHF | 79 × 13 | 1.078 | 1.107.106 | 97 | No usa la familia |
| USDJPY | 88 × 13 | 1.078 | 1.233.232 | 97 | 12 |
| NZDUSD | 87 × 13 | 1.078 | 1.219.218 | 97 | 11 |

**Qué se probó.** Coinciden timestamps y las cuatro columnas OHLC entre el lago G10 y el insumo del productor. Se verificaron hashes de los NPZ de entrenamiento y se reconstruyeron todos los slots con exactamente las columnas seleccionadas, barra cerrada, 13 pasos con separación de dos horas, normalización expansiva sobre filas admitidas y estadísticos anteriores a cada fila. Ninguna entrada de estos tres checkpoints es una publicación macro: las familias seleccionadas se derivan de las barras del par. Esto demuestra paridad computacional, no que el broker hubiera entregado cada barra antes del minuto de entrada (no hay sellos de recepción).

**Prueba de prefijo.** Por familia y par: (1) recalcular desde el comienzo del archivo, con corte en diciembre de 2023, y contrastar todos los orígenes con el almacén; (2) repetir truncando en el primer y último origen de cada mes y en **cada origen que coincide con un refresco espectral**. Fueron 20, 22 y 21 cortes distintos en CHF, JPY y NZD, respectivamente. No falló ninguna familia distinta de multitaper en esos cortes. El wavelet de NZD usa medias diádicas retrospectivas, no db4 centrada; el EMD materializado se reprodujo con el proxy retrospectivo. No extrapolar a otro productor.

**Causa y corrección comprobada.** El multitaper toma 256 retornos y se refresca cada 96 filas desde el origen del archivo. El productor itera `range(window, n, step)` y escribe en `end-1`: en un refresco, al recibir exactamente `n=end` filas deja el valor viejo, pero procesa el nuevo retrospectivamente al llegar otra barra. No necesita *el precio* de esa otra barra. La referencia causal de este informe toma el mayor `end <= n` que corresponde al calendario de refrescos y usa sólo los 256 retornos hasta ese cierre. Reproduce **exactamente** 14.454 valores en cada par sobre todos los slots distintos de las ventanas usadas. Un productor de sólo anexado que nunca corrige su último valor podría afectar 143 ventanas de JPY y 155 de NZD que tocan un refresco; son ventanas expuestas, no operaciones que hayan cambiado de decisión. Para integrar, corregir el calendario del multitaper sin cambiar inadvertidamente las demás familias, persistir el origen del contador y probar paridad con cada nuevo cierre. La referencia de esta auditoría no modifica los servicios ni el lago.

**Causa independiente: horario.** El constructor original aplica la sesión a la hora nominal *antes* del z expansivo, el ensamblaje de ventanas y el STL del target. Con el reloj de [506](../506_h6_price/README.md), 97/1.078 orígenes por par están fuera de la máscara de apertura nominal martes 09–viernes 09 al convertirlos a hora efectiva. No son 97 operaciones imputadas al PnL de 506: allí se volvió a filtrar antes de medirlo. Filtrar las salidas no recompone la población, el normalizador ni las etiquetas del entrenamiento. El desfase estacional se verificó en el tramo 506, no en todos los años históricos.

**Decisión para cartera.** No usar estos tres archivos como una cinta de propuestas certificada. El siguiente trabajo de datos es reconciliar primero el reloj en todo el tramo de construcción con una fuente independiente y documentar la convención de apertura/cierre de barra; aplicar luego el reloj físico *antes* de cualquier máscara, scaler, ventana y target, comparar admisiones y repetir selección/refit si cambian. Para inferencia en tiempo real se requiere además la hora efectiva de disponibilidad. Una vez superado esto: mismas propuestas congeladas para ambos brazos, una orden por activo, un brazo con presupuesto uniforme y otro con ponderación por riesgo pasada; ninguno cambia BUY/SELL/NOP. Sin decisiones de sizing a partir del MAE o del PnL de 506.

Archivos: [detalle por familia y hash](families.csv), [recetas y paridad de ventanas](windows.csv), [replay espectral](spectral.csv). Reproducción en CPU desde la raíz, con la misma copia del builder de Retsu:

```bash
python -m tools.role507_prefix "$LAKE" "$BUILDER" "$RECIPES" "$ARRAYS" docs/work_plan/506_h6_price/forecasts.csv.gz "$OUT"
python -m tools.role507_spectral "$LAKE" docs/work_plan/506_h6_price/forecasts.csv.gz "$OUT/spectral.csv"
python -m pytest -q tests/test_role507_spectral.py
```
