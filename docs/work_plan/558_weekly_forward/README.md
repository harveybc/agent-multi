# 558. Recalibrar el margen cada lunes no supera al margen fijo

[Protocolo previo](PROTOCOL.md), `779f7181`. EURUSD, pesos y costes de 555.
Cada orden conserva el margen de su semana de apertura. Antes de la primera
semana con evidencia, HOLD; posteriormente se usan las 13 semanas calendario
anteriores como maximo, sin aceptar semanas con posiciones pasivas aun no
liquidadas al corte. Se elige el margen con la regla de 555, no se vuelve a
ajustar la red ni el escalador. Ninguna operacion real. Todas las decisiones
y USD del control se reconciliaron por apertura con el archivo de 556.

| Evaluacion | Estado semanal (cierres, USD) | Estado fijo USD | Estado + estacional semanal (cierres, USD) | Combinado fijo USD |
|---|---:|---:|---:|---:|
| 2021 | 108, -56,65 | +188,22 | 125, -191,91 | +423,84 |
| 2022 | 101, +1626,89 | +2098,15 | 130, +428,38 | +634,66 |
| 2023 | 86, -454,40 | -342,98 | 114, -420,21 | +52,42 |
| Total | 295, +1115,84 | +1943,39 | 369, -183,75 | +1110,92 |

USD = diferencia por salida frente a mantener las mismas unidades hasta las
barreras o calendario. No es retorno de cuenta con nuevas entradas. Los dos
brazos comparten las 1.251 aperturas (1.025 con turno), 153 semanas activas.
Estado cambia la accion o su momento en 265 posiciones, combinado en 319.
El semanal resta frente al fijo en cada ano con ambos brazos. Intervalos
descriptivos semanales 95 %, estratificados por ano: estado menos fijo
[-3713,33; +1951,56] USD y combinado menos fijo [-3939,05; +1382,52] USD.
Frente a HOLD tambien incluyen cero. No demuestra inferioridad universal ni
ventaja reproducible; el intervalo no recoge incertidumbre de reentrenamiento.

**Arranque separado.** En los tres Q4, sin semanas iniciales prestadas del
fit, se puntuaron 40 semanas y 315 ordenes por brazo. HUBO HOLD por falta
de historia en 2, 6 y 12 aperturas respectivamente, ninguna en los anos
siguientes. El estado semanal dio +316,55 / -45,67 / -404,77 USD; el
combinado +280,58 / -250,13 / +147,70 USD. El fijo que ve todo Q4 **no**
es control prospectivo dentro de ese trimestre, pero si estaba disponible
en los anos de la tabla. No sumar Q4 a la evaluacion anual.

**Decision.** No adoptar la recalibracion semanal ni buscar otra longitud
de ventana en estos mismos resultados. Conservar HOLD y el margen fijo
como referencias; la ventaja del fijo sobre HOLD tampoco quedo establecida
en 555. La evidencia aplica a la seleccion semanal del margen, no a
reentrenar semanalmente el predictor o volver a entrenar el cerrador.

[Resumen por periodo](summary.csv) · [Historia disponible, margen y actividad
por lunes](weeks.csv) · [Libro pareado](orders.csv.gz) ·
[Intervalos](intervals.csv). Reproduccion: `python -m tools.role558_weekly_forward
SRC MARKET RECIPE FOLDS` con los mismos insumos de 555. Inf = mantener.
