# 513. ¿El valor SELL ordena las oportunidades de USDJPY H6?

**Decisión: no usar este score para priorizar aperturas o incrementar exposición.**
La diferencia predicha entre la venta mejor y peor puntuada de cada grupo histórico fue +19,27 pb. La diferencia de retorno ejecutable fue −2,33 pb. El umbral del árbitro no basta para explicar esta falta de ordenación: el análisis primario incluye candidatos BUY y NOP antes de cualquier filtro de intensidad.

| Muestra | Orígenes comparados | Grupos día/hora | Mejor puntuación: neto | Peor: neto | Diferencia e IC descriptivo 95 % | Pares bien ordenados |
|---|---:|---:|---:|---:|---:|---:|
| Histórico 2020-H1 a 2023-H1 | 4.766 | 1.302 | −6,18 | −3,85 | −2,33 [−5,82; +1,56] | 48,13 % |
| Histórico con ranura libre | 2.867 | 1.027 | −5,83 | −2,59 | −3,24 [−6,03; −0,51] | 48,26 % |
| Origen de la hipótesis, 2023-H2 | 667 | 186 | −1,92 | −1,53 | −0,39 [−11,58; +14,24] | 48,43 % |
| 2023-H2 con ranura libre | 408 | 146 | −3,23 | −4,47 | +1,24 [−3,66; +7,98] | 50,00 % |

Unidades: pb netos por venta hipotética de nominal fijo. Una celda compara una misma hora y día UTC en hasta cuatro semanas próximas del mismo semestre. Se promedian extremos por celda, no por volumen; una coincidencia de netos vale medio acierto en la concordancia. De los 4.834 orígenes históricos elegibles, 4.766 permitieron comparación, con 6.589 pares de puntuaciones distintas en 45 grupos temporales. Los pares y las ventas hipotéticas pueden solaparse y no constituyen un libro de operaciones. Solo dos de los siete semestres tuvieron diferencia positiva en el análisis primario. El intervalo agregado incluye cero: no prueba una inversión estable de la señal. Las comparaciones dentro del bloque corto de 2023-H1 se apoyan en solo tres grupos temporales.

**Control de identidad.** Se cargaron los siete checkpoints de 512 verificando sus hashes, dataset y receta. Para 2023-H2 se usaron las dos salidas publicadas de 511. Las decisiones y las intensidades reconstruidas coincidieron con las de 512, y el precio neto de cada venta efectivamente abierta se reconcilió con su libro (tolerancia absoluta 1e−9 pb). No hubo entrenamiento, selección de umbrales ni acceso a 2024. La sensibilidad de ranura libre usa únicamente las posiciones abiertas antes del origen, incluidas las que aún ocupaban la ranura en el instante de salida.

**Interpretación.** Esto localiza una debilidad del score de estas cabezas y entradas, no su causa ni la imposibilidad de aprender con otra representación. No invertir el signo ni abrir DEAP a partir del resultado. Un próximo control falsable es aplicar el mismo ranking al tramo de ajuste de cada cabeza frente a sus predicciones cronológicas fuera de muestra: si solo ordena en ajuste, investigar estabilidad temporal; si tampoco ordena allí, comprobar objetivo, capacidad y un control con señal conocida antes de añadir complejidad.

[Protocolo](PROTOCOL.md), [resumen por semestre](summary.csv), [celdas](cells.csv.gz), [puntuaciones y retornos por origen](opportunities.csv.gz). Reproducción en CPU con el entorno de 512: `python -m tools.role513_rank SRC509 JOBS509 BUNDLE CACHE511 CLOSURES WORK_PLAN MODELS512 OUT`.
