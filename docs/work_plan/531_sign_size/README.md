# 531. El tamaño variable aporta información más allá del signo

**USDJPY H6, incremento estacional.** En ambos semestres de 2020, las cinco cabezas de 66 entradas obtuvieron menor MAE con su pronóstico continuo que con el mismo signo y una magnitud constante optimizada por cabeza en TRAIN. Es una comparación de pronósticos archivados, no un nuevo entrenamiento ni una simulación de órdenes.

| 66 entradas | Orígenes | Acierto signo | Persistencia | Signo × mediana típica | Signo × mejor constante TRAIN | Continuo | Ahorro continuo vs mejor constante (IC semanal 95 %) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Monitor 2019-S1 | 1.104 | 61,39 % | 0,106176 | 0,133654 | 0,106981 | 0,099974 | +0,007006 [0,003538; 0,010690] |
| Selección 2019-S2 | 1.080 | 62,15 % | 0,109100 | 0,131101 | 0,107121 | 0,104756 | +0,002365 [−0,002352; 0,007016] |
| 2020-S1 | 1.080 | 59,91 % | 0,154618 | 0,169874 | 0,151244 | 0,145426 | +0,005818 [0,001595; 0,009950] |
| 2020-S2 | 1.149 | 58,62 % | 0,117419 | 0,147128 | 0,120486 | 0,116271 | +0,004215 [0,000346; 0,007831] |

La magnitud típica fue 0,129107 (mediana del tamaño observado en 5.504 orígenes TRAIN). Las mejores constantes no negativas de las cinco cabezas de 66 estuvieron entre 0,065249 y 0,066616: predecir el movimiento típico entero apuesta demasiado cuando el signo también puede fallar. Se minimizó MAE, no MSE; los signos nulos no informan la constante. Se promedian pérdidas por origen, no pronósticos; acierto de signo sobre pares cabeza-origen no nulos. Los intervalos por semana son descriptivos. No se accedió a datos posteriores a 2020.

**65 frente a 66 en 2019.** Delta de pérdida = 65 menos 66, positivo perjudica al modelo reducido. La identidad por origen es MAE = error de magnitud + penalización de signo; esta última vale dos veces la menor de las dos magnitudes cuando los signos son opuestos y cero en otro caso.

| Corte | Delta magnitud | Delta penalización de signo | Delta MAE total |
|---|---:|---:|---:|
| 2019-S1 | −0,00034943 | +0,00019294 | −0,00015649 |
| 2019-S2 | −0,00020135 | +0,00022551 | +0,00002416 |

En S2, 65 acertó 3.358 signos frente a 3.356 con 66 entre 5.400 pares cabeza-origen (1.080 ventanas compartidas). No es un deterioro de frecuencia de acierto: el coste adicional ponderado de los signos erróneos aumentó. La compensación explica el delta del MAE; no demuestra que los extractores no puedan aprender sin el retorno simple.

**Variación temporal.** Octubre 2020: 63,80 % de acierto, penalización media de signo 0,017406, MAE continuo 0,084674. Noviembre: 42,67 %, penalización 0,063734 y MAE 0,160069; también subió el error de magnitud de 0,067269 a 0,096335. Ese mes la mejor constante TRAIN (MAE 0,156717) redujo un poco el daño, pero tampoco alcanzó a persistencia (0,137735). No introducir una excepción por mes. Los 24 meses de la receta de 66 y los 12 meses de la de 65 figuran en [el archivo mensual](months.csv).

**Decisión:** mantener el pronóstico continuo y la referencia de 66. Para responder si se puede *aprender* sin retorno simple, hace falta el contraste A/B de extremo a extremo (ambos entrenables, mismas ventanas y semillas emparejadas), con tolerancia de no inferioridad fijada antes de evaluar otro tramo. No extrapolar a rentabilidad.

[Protocolo previo](PROTOCOL.md) (`3d8755a4`), [constantes por cabeza](sizes.csv), [semestres](semesters.csv), [contrastes con intervalos](contrasts.csv), [hashes de archivos fuente](sources.json). Reproducción CPU: `python -m tools.role531_sign_size`; verificación: `python -m pytest -q tests/test_role531_sign_size.py`.
