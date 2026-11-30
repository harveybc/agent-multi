# 512. ¿USDJPY sabía cuándo vender?

**No se detectó una ventaja reproducible en el momento de entrada.** En el bloque que originó la hipótesis el modelo ganó con las ventas, pero los calendarios comparables ganaron más. En siete semestres anteriores las ventas del procedimiento histórico perdieron después de costes y su diferencia respecto al reloj fue pequeña. No usar este resultado para subir el peso del par.

| Muestra | Frecuencia igualada | Ventas | Con fecha alternativa | Modelo | Reloj | Diferencia en pb/venta (IC 95 % por grupos) |
|---|---|---:|---:|---:|---:|---:|
| Histórica: 2020-H1 a 2023-H1 | Semanal | 195 | 17 | −6,66 | −6,40 | −0,26 [−1,18; +0,41] |
| Histórica: mismos bloques | Cada cuatro semanas | 195 | 112 | −6,66 | −6,69 | +0,04 [−1,84; +1,68] |
| Original de 511: H2 2023 | Semanal | 52 | 17 | +3,97 | +5,94 | −1,97 [−4,20; −0,09] |
| Original de 511: H2 2023 | Cada cuatro semanas | 52 | 37 | +3,97 | +6,99 | −3,02 [−9,00; +0,26] |

Son puntos básicos **netos por venta** sobre nominal unitario, no porcentaje de cuenta ni resultado de cartera. Los +3,71 pb publicados en 511 corresponden a las 56 operaciones, cuatro de ellas compras; +3,97 corresponde solo a las 52 ventas. Las cuatro compras ocuparon su ranura habitual también en los controles. Se reprodujeron los orígenes, lados y netos del libro completo de 511 antes de comparar calendarios. No se utilizó 2024.

**Qué se comparó.** La referencia original usa los pronósticos guardados. No aplicamos sus 29 columnas elegidas en 2023 a períodos anteriores. Para estos se aplicó la selección de familias de 509 antes de 2020: 5.504 ejemplos para la cabeza preparatoria, 1.104 para parada, 1.080 para selección. El entrenamiento paró en la época 207, campeón 127; quedaron 66 entradas de technical, EMD, fracdiff e Hilbert. Para cada semestre se recalculó la misma cabeza económica ridge de 511 sobre el encoder congelado (208 valores, semilla 7), con 5.207 a 9.770 ejemplos anteriores y purga de seis horas. Son siete evaluaciones cronológicas del procedimiento, no siete réplicas del checkpoint de 2023. En H1 2023 solo hubo cinco ventas. El filtro fuerte inicia su ventana en cada bloque como en 511.

**Qué controla el reloj.** Se enumeraron permutaciones de semanas cercanas conservando el lado, día y hora UTC, nominal y duración de cada venta, hora ejecutable, restricciones de calendario y ranura. Cada alternativa paga los precios y costes de sus propias fechas. Los valores del reloj son medias exactas de esas agendas, no el mejor calendario visto después. Una venta se llama móvil solo si alguna permutación válida deja su origen sin venta. La prueba semanal es poco informativa cuando no hay movilidad. La sensibilidad de cuatro semanas da más alternativas sin cambiar el número total de ventas. El reloj es un contrafactual condicionado al libro observado, no una política implementable que conozca de antemano su frecuencia futura.

**Incertidumbre.** Intervalos percentiles descriptivos con 20.000 remuestreos de grupos de hasta cuatro semanas, ponderando por número de ventas. En el histórico, la fracción de calendarios aleatorizados con resultado igual o superior al observado fue 0,683 en el primario y 0,486 en sensibilidad. Los bloques anteriores forman parte del histórico de desarrollo. Este contraste no establece que toda señal de USDJPY carezca de información, ni que una política de ventas programadas sea rentable.

**Decisión:** cerrar la hipótesis de promover el SELL fuerte H6 por el +3,71 de 511. Conservar pesos y órdenes como control. Para una línea posterior, priorizar comprobar si las estimaciones netas ordenan correctamente oportunidades fuera de muestra frente a un reloj, antes de optimizar volumen o cartera.

**Evidencia y reproducción:** [protocolo previo](PROTOCOL.md), [resultados por semestre](summary.csv), [permutaciones y movilidad por grupo](strata.csv), [cortes de ajuste](fits.csv), [identidades y columnas](mask.json), [órdenes](ledger.csv), [pronósticos](forecasts.csv.gz). Con el entorno e insumos de 511, ejecutar en orden `python -m tools.role512_mask SRC509 BUNDLE JOBS509 MODELS512` y `python -m tools.role512_timing SRC509 JOBS509 BUNDLE CACHE511 CLOSURES WORK_PLAN MODELS512 OUT`. El preparatorio usa GPU y el contraste posterior CPU.
