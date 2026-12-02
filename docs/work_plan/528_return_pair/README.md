# 528. ¿El log-retorno compensa la ausencia del retorno simple?

**No queda demostrada la sustitución en la red congelada.** Las dos entradas normalizadas tienen correlación 0,9999993 en el último lag de 2019-H2. Sin embargo, el efecto de retirar ambas sobre el MAE es cercano a la suma de los efectos individuales en ese semestre. El criterio de penalización conjunta mayor que la aditiva no pasa. Esto no demuestra equivalencia ni que las dos columnas sean necesarias para una red reentrenada.

| MAE estacional H6 USDJPY, media de pérdidas de las 5 cabezas | Intacto | Sin retorno simple | Sin log-retorno | Sin ambos |
|---|---:|---:|---:|---:|
| Selección 2019-H2 (1.080 ventanas) | 0,104756 | 0,104784 | 0,104797 | 0,104835 |
| Monitor 2019-H1 (1.104 ventanas) | 0,099974 | 0,099828 | 0,099898 | 0,099883 |

**Selección H2.** Retirar ambos empeora el MAE en las cinco cabezas, +0,00007957 de media (IC descriptivo semanal 95 % [−0,00019185; +0,00032553]). Si los efectos se sumasen exactamente, se esperaría +0,00006930. La diferencia es **+0,00001026** [−0,00000213; +0,00002342]; positiva en cinco cabezas, pero solo en 15 de 26 semanas. Una vez retirado el simple, quitar además el log añade +0,00005108 al MAE; en el orden inverso, quitar el simple añade +0,00003875. Ambos intervalos condicionales incluyen cero.

**Monitor H1.** Retirar ambos *mejora* la media en −0,00009144 [−0,00029134; +0,00013207]. Las mejoras individuales sumaban −0,00022280: la interacción es por ello positiva, +0,00013136 [+0,00000159; +0,00038713], aunque la retirada conjunta no perjudicó la media. Una interacción positiva por sí sola no significa que conservar ambos mejore el pronóstico. Este corte participó en la parada y no sustituye al primario.

**Qué se comprobó.** Mismos pesos, escala, timestamps, etiquetas y entradas que en 527. En cada intervención se anulan exclusivamente los canales indicados en los 13 lags. Los brazos intacto y sin retorno simple reproducen exactamente 527. Antes de aplicar la pérdida, la interacción media absoluta en el pronóstico fue 0,0000650 en H2 y 0,0005431 en H1: no hay identidad funcional entre los brazos. Los intervalos son pareados por semana; las cinco cabezas no se contaron como cinco realizaciones independientes del mercado. Al anular solo una de dos señales muy correlacionadas se puede crear una combinación infrecuente en entrenamiento; la prueba mide sensibilidad al enmascaramiento, no capacidad de sustitución tras refit.

**Decisión:** mantener las 66 entradas en la receta congelada. Cerrar esta prueba de la pareja sin buscar un semestre favorable. Si la pregunta posterior es si se puede ahorrar una columna, el contraste distinto es un refit pareado con y sin una columna preespecificada, con las mismas ventanas de TRAIN, órdenes de lotes y controles de transferencia de pesos. No se modificó producción, no se puntuó 2020 ni se seleccionó por P&L.

[Protocolo previo](PROTOCOL.md) (c2e1ccee), [efectos e intervalos](summary.csv), [por cabeza](by_head.csv), [por semana](weekly.csv), [paridad y hashes](audit.json), [predicciones H1](paired_early_stop.csv.gz) y [H2](paired_family_selection.csv.gz).

Reproducción CPU, entorno de 525: `python -m tools.role528_return_pair SRC509 DATA_NPZ JOBS509 MODELS512 EXPORT523 HEADS525 CONTROL527 OUT`. Prueba independiente de métricas y remuestreo desde las predicciones: `python -m pytest -q tests/test_role528_factorial_receipt.py`.
