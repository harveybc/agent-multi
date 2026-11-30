# 510. ¿Explican los errores grandes la pérdida a seis horas?

Se utilizaron las predicciones congeladas de 509 y las cotizaciones bid/ask indicativas a un minuto. No se reentrenó ni se ajustó el umbral. La tabla representa el segundo semestre de 2023, señales fuertes según el umbral de amplitud de 509, una sola posición por par, salida a seis horas. Las métricas monetarias son puntos básicos por orden sobre el nominal, no retornos de cuenta.

| Par | Órdenes | Aciertos de precio | Aporte de los aciertos | Aporte de los errores | Bruto | Spread y conversión | Comisión | Neto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NZDUSD | 33 | 18 | +16,90 | −13,38 | +3,52 | 1,11 | 4,00 | −1,59 |
| USDCHF | 45 | 22 | +10,34 | −10,92 | −0,58 | 1,28 | 4,00 | −5,86 |
| USDJPY | 49 | 27 | +6,76 | −5,68 | +1,08 | 0,95 | 4,00 | −3,87 |

Los aportes se dividen por todas las órdenes del par, no solo por sus aciertos o errores. En NZDUSD los 14 movimientos de al menos 30 pb aportaron +5,81 pb brutos por orden del libro; en USDCHF los 11 aportaron −1,23; en USDJPY los cuatro aportaron +1,39. El tamaño realizado solo se usa para atribución posterior al cierre: nunca para seleccionar órdenes. No hay un patrón universal de pérdidas por movimientos grandes.

**¿Falló el pronóstico o el objetivo?** Se acertó el signo del cambio estacional a pesar de equivocarse en el signo del precio en 11 de 15 errores de NZDUSD, 15 de 23 de USDCHF y 14 de 22 de USDJPY. Una mejora del MAE estacional no garantiza que la orden gane dinero.

**Control temporal.** En enero-junio de 2023 se usaron las cabezas preparatorias congeladas, semilla 7, con las 114 entradas y sin la máscara elegida posteriormente. Se comprobó el MAE archivado del tramo de parada antes de generar las predicciones. La selección de filas no exige que exista la etiqueta estacional posterior. Con la misma restricción de posición, el neto fuerte fue −3,90 pb en NZDUSD (15 órdenes), −1,62 en USDCHF (7) y −17,59 en USDJPY (6). El número de operaciones es pequeño y estas cabezas no son las finales: el control no es una réplica independiente del modelo final. No se utilizó 2024 para este contraste.

**Trazabilidad.** Se verificaron las identidades de los archivos de etiquetas y las 12 combinaciones de par, señal y tipo de libro contra 509. En los libros de una posición se comprobaron lado y neto de cada orden. Tablas: [resumen](summary.csv), [signo](sign.csv), [magnitud realizada](magnitude.csv), [estacional frente a precio](target_price.csv), [control temporal](inner_control.csv), [identidades](inner_lineage.csv) y [cotizaciones del control](inner_quotes.csv).

**Decisión.** No promover estas señales a asignación de cartera. El siguiente contraste propuesto es comparar el objetivo estacional con un objetivo económico sobre cotizaciones ejecutables, manteniendo constantes entradas, períodos, regla de ejecución y costes.
