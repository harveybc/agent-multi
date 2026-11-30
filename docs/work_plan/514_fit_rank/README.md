# 514. Ranking SELL en ajuste frente al semestre posterior

**Dictamen:** las siete cabezas económicas guardadas de USDJPY H6 sí separan en ajuste las ventas mejor puntuadas de las peor puntuadas. Esa ventaja relativa no se traslada de forma fiable al siguiente semestre. Tampoco basta para obtener ganancia neta en ajuste: incluso la media de los extremos superiores de cada cabeza fue ligeramente negativa o peor (entre −0,009 y −1,665 pb). No usar esta señal para abrir más órdenes, optimizar umbrales o asignar capital.

| Cabeza | Filas TRAIN | Diferencia TRAIN, pb | Diferencia posterior, pb | Concordancia TRAIN | Concordancia posterior |
|---|---:|---:|---:|---:|---:|
| 2020-H1 | 5.207 | +10,00 | +3,56 | 55,9 % | 49,1 % |
| 2020-H2 | 5.952 | +9,45 | −3,66 | 55,2 % | 47,9 % |
| 2021-H1 | 6.697 | +8,19 | −0,89 | 54,9 % | 47,0 % |
| 2021-H2 | 7.455 | +7,77 | −2,71 | 54,2 % | 47,4 % |
| 2022-H1 | 8.233 | +7,06 | +2,15 | 53,6 % | 51,2 % |
| 2022-H2 | 9.005 | +5,86 | −6,65 | 53,1 % | 46,5 % |
| 2023-H1 | 9.770 | +6,99 | −21,83 | 52,2 % | 46,8 % |

Diferencia = retorno neto de la venta con mayor puntuación menos el de la de menor puntuación dentro del mismo día y hora UTC y grupo de hasta cuatro semanas, con celdas igualmente ponderadas, como en 513. No es retorno de cuenta. Los TRAIN son expansivos y se solapan: no sumar sus filas ni interpretar las siete cabezas como réplicas independientes. En 2023-H1 hay solo tres grupos temporales fuera de ajuste. Para los siete bloques posteriores juntos se conserva el resultado de 513: −2,33 pb (IC descriptivo [−5,82; +1,56]).

**Control en las mismas fechas.** Se cruzaron por origen los pronósticos previos con las filas posteriormente incluidas en el siguiente ajuste. Se exigió igualdad de retornos, celdas y marcas de tiempo. El diferencial subió en los seis períodos con sucesor y también la concordancia en los seis. Por ejemplo, en 765 orígenes comunes de 2022-H2 el diferencial fue −6,11 pb para la cabeza que aún no había visto el período y +34,64 para la que ya lo incorporaba. Esta última cifra no es una mejora disponible en vivo. La composición del período ya no explica el cambio entre estas dos lecturas, pero el control no distingue un ajuste al ruido de una relación de mercado temporal.

**Identidad y ejecución.** Reconstrucción en CPU de las filas y etiquetas ejecutables originales de 512, sin actualizar pesos. Se verificaron los hashes de las siete cabezas, del dataset, de la receta y de las cotizaciones, conteos y última fecha de ajuste, purga H6, medias y escalas, y las ecuaciones normales del objetivo ridge para ambas salidas (residuo absoluto máximo 1,12e−14). Se reconciliaron las métricas posteriores con 513. Todas las mediciones son del universo de oportunidades, no una simulación de cuenta. No se usó 2024 ni el bloque de descubrimiento 2023-H2.

**Siguiente control propuesto:** repetir la estimación de la ventaja en TRAIN con la misma capacidad pero etiquetas de semanas permutadas dentro de períodos comparables, preservando el horario y la dependencia dentro de cada semana, y comparar con el ajuste real. Esto estima qué separación aparente puede producir el método sin la correspondencia original entre ventana y retorno; no diagnostica por sí solo todos los tipos de cambio temporal.

[Resultados por cabeza, intervalos y extremos](fit_vs_forward.csv), [antes y después en las mismas fechas](same_dates.csv), [verificación](verification.csv). Reproducción: `python -m tools.role514_fit_rank SRC509 JOBS509 BUNDLE CACHE511 CLOSURES WORK_PLAN MODELS512 OUT`.
