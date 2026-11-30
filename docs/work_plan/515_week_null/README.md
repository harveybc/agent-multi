# 515. ¿Es excepcional el ranking SELL observado en TRAIN?

**No frente a este control.** En USDJPY H6, la separación mediana entre la venta mejor y peor puntuada fue +7,29 pb con etiquetas reales y +7,50 pb en el control que intercambia semanas. Incluso sustituyendo cada semana por su pareja, la separación en el propio ajuste fue +8,06 pb. El buen ranking de TRAIN en 514 no basta para defender una señal económica transferible.

| Mediana de las siete cabezas, pb alto menos bajo | Etiquetas reales | Mediana de 999 permutaciones | Banda central 95 % del control | Cola superior (+1) | Intercambiar todos los pares |
|---|---:|---:|---:|---:|---:|
| TRAIN, frente a las etiquetas usadas en cada ajuste | +7,29 | +7,50 | [+5,85; +9,32] | 0,613 | +8,06 |
| Semestre posterior, siempre frente a retornos reales | −2,37 | −1,80 | [−4,33; +0,60] | 0,673 | −0,68 |

Las cifras no son beneficio de cuenta. La banda describe la variación entre reajustes permutados, no un intervalo de confianza del retorno real. El intercambio de todos los pares es una sensibilidad adicional calculada después del contraste principal; no interviene en las colas. No se eligió ninguna permutación para desplegarla.

**Soporte y alcance.** Se conservaron entre 4.930 y 9.164 filas por cabeza (93,8–94,7 % de sus TRAIN originales), repartidas en 90 a 168 pares de semanas. En promedio el sorteo movió un 50 % de las filas. Cada semana se desplazó como un bloque en los horarios compartidos; ambos lados de la operación conservaron su relación. Los TRAIN son expansivos y no independientes. Las monedas de los pares coincidentes se sincronizaron entre cabezas antes de calcular la mediana conjunta. Ninguna de las siete separaciones TRAIN reales quedó fuera de su banda central individual. En 514 la mediana TRAIN con el soporte completo fue +7,77 pb y la mediana cronológica fue −2,71 pb; restringir filas no cambia la lectura.

**Verificación.** En cada corte se verificaron identidad del dataset, receta, pesos y cotizaciones; las ecuaciones del ajuste original y su ranking se reconciliaron con 514 y las predicciones originales con 513. Se ajustaron las dos salidas ridge sin cambiar el encoder ni la penalización. La solución agrupada con permutación identidad reprodujo el estimador directo en el monitor. No se modificaron checkpoints, no se usó 2023-H2 ni 2024. Las etiquetas permutadas solo se usan en la prueba; ningún control modifica el mercado de evaluación.

**Decisión y límite.** La separación aparente en TRAIN puede reproducirse sin la correspondencia original entre ventana y retorno. Este experimento no establece que todo sea ruido, que no exista señal a otros horizontes o que la cantidad de datos sea suficiente: el nulo preserva el horario y la estructura local del mercado. No pasar este SELL a DEAP, volumen o cartera. Como prueba de instrumentación distinta de seguir optimizando el negativo, usar una señal causal conocida de magnitud declarada en una copia del target y comprobar si el pipeline recupera su ranking en períodos posteriores.

[Protocolo primario](PROTOCOL.md), [resultados por cabeza](summary.csv), [las 999 réplicas y el ajuste real](draws.csv.gz), [pares y cobertura horaria](pairs.csv). Reproducción en CPU con el entorno de 512: `python -m tools.role515_week_null SRC509 JOBS509 BUNDLE CACHE511 CLOSURES WORK_PLAN MODELS512 OUT`.
