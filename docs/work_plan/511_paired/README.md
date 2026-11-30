# 511. Cambiar el objetivo estacional por el retorno ejecutable a seis horas

**Dictamen:** USDJPY pasa a neto positivo; no demuestra una ventaja estable para elegir dirección. NZDUSD pierde menos y USDCHF pierde más. Ningún intervalo semanal pareado excluye cero. No promover estos modelos ni modificar los pesos del portafolio.

| Par | Filtro | Estacional: órdenes | Neto pb/orden | Ejecutable: BUY/SELL | Neto pb/orden | Acierto neto ejecutable |
|---|---|---:|---:|---:|---:|---:|
| NZDUSD | Sin umbral de intensidad | 85 | −4,07 | 65/5 | −3,37 | 45,7 % |
| NZDUSD | Fuerte | 43 | −7,53 | 48/6 | −2,43 | 48,1 % |
| USDCHF | Sin umbral de intensidad | 77 | −5,65 | 37/21 | −8,11 | 31,0 % |
| USDCHF | Fuerte | 44 | −5,93 | 35/17 | −6,71 | 38,5 % |
| USDJPY | Sin umbral de intensidad | 105 | −3,27 | 8/86 | +0,71 | 39,4 % |
| USDJPY | Fuerte | 52 | −2,35 | 4/52 | +3,71 | 50,0 % |

## Qué se mantuvo fijo

Mismas ventanas corregidas de 509, máscaras seleccionadas antes del monitor (109/109/29 entradas respectivamente), encoder de la receta en semilla 7 congelado, 208 valores por ventana. Ambas cabezas son regresiones lineales de dos salidas, ajustadas por mínimos cuadrados con regularización ridge de 0,01 sobre el error medio, intercepto sin penalizar y estandarización de los embeddings exclusivamente en TRAIN. Solución directa: no hay épocas, paciencia ni selección por resultados del monitor. Es un contraste del objetivo condicionado al mismo encoder, no una comparación del refit neuronal completo de 509 contra una regresión nueva. Los retornos de la columna estacional son los del **control emparejado**, no los de 510.

Para BUY y SELL el brazo económico aprende el neto de la entrada al bid/ask de t+1 minuto y la salida al bid/ask de t+6 horas, con conversión a nominal USD y dos pb de comisión por lado según 506. En el control se sustituye únicamente el movimiento direccional bruto por el incremento estacional en pb sobre el mid de entrada; se conservan las mismas fricciones por lado. Los precios posteriores solo forman etiquetas de entrenamiento o liquidaciones, nunca entradas. En ambos brazos, NOP vale cero; gana el lado con mayor valor estimado estrictamente positivo y los empates son NOP. El filtro fuerte adicional aplica el cuartil 75 móvil de intensidad con desplazamiento de un origen (168 predicciones, mínimo 32); no modifica los pesos y no ejecuta señales NOP.

## Fechas y ejecución

Partición definida: ajuste antes de julio de 2023, monitor en H2 de 2023, sin abrir 2024. **Cobertura efectiva** con ventanas y etiquetas de ajuste emparejadas: 14-jul-2016 a 17-feb-2023; 10.124, 10.132 y 9.983 filas. El monitor tuvo 1.078 orígenes por par, del 2-ago al 29-dic en 22 semanas. No se imputaron meses sin ventanas. El ajuste exige etiquetas estacionales válidas y cotización ejecutable exacta para ambos lados, sesión permitida y sin rollover. Antes del inicio del calendario explícito se excluyen además las 12 h a cada lado de interrupciones de cotización de más de 12 h; es un filtro retrospectivo sobre etiquetas. En evaluación se pronostica con solo input_ok, sin consultar disponibilidad futura, y se usa el replay cronológico de 509 con su calendario explícito, una sola posición por par y retraso de liquidación si falta el minuto de salida.

Se reprodujeron los seis libros originales de 509 (conteo y media neta, tolerancia 1e−9 pb) antes de interpretar el resultado. En los nuevos libros se reconciliaron ambos lados con los precios de entrada y salida de cada orden. Las sumas son de pb con nominal unitario, no retorno compuesto de cuenta.

## Qué explica el positivo

USDJPY fuerte dio +3,71 pb/orden. Vender siempre en esas mismas 56 aperturas dio +3,05: cambiar el lado aportó solo +0,66 pb/orden. Este control retrospectivo fija las aperturas; no prueba que elegir **cuándo** vender carezca de valor. La diferencia entre políticas, sumando todos sus trades en las mismas semanas, fue +14,99 pb/semana, intervalo percentil de remuestreo pareado de semanas [−10,67; +48,53] (10.000 remuestras, descriptivo, sin corrección por multiplicidad). El siguiente contraste pertinente sería evaluar la selección del momento de venta contra un reloj con frecuencia y exposición comparables en otros bloques temporales, fijando por adelantado las reglas y sin trasladar máscaras aprendidas del futuro.

## Artefactos

[Resultados y controles de lado fijo](results.csv), [comparación semanal](paired_weeks.csv), [predicciones BUY/SELL y decisión por origen](scores.csv.gz), [libro de órdenes](ledger.csv), [filas e identidades de las seis cabezas](lineage.csv), [inventario de cotizaciones históricas](quote_manifest.csv). Los pesos se guardaron bajo la clave local de experimento `511-paired`. Reproducción: `python -m tools.role511_quotes BUNDLE CACHE` y luego `python -m tools.role511_paired SRC509 JOBS509 BUNDLE CACHE CACHE506 CLOSURES WORK_PLAN MODELS OUT`, con el entorno de 509. No distribuir ni sustituir cotizaciones faltantes.
