# 516. ¿Detecta el entrenamiento una señal causal conocida?

**Sí en la salida del encoder; parcialmente para una entrada que debe atravesarlo.** En la prueba principal a 20 pb, la señal latente superó los tres criterios fijados antes de la ejecución en el [protocolo](PROTOCOL.md), commit 57b5fb26. La señal derivada de la entrada existente `technical.return_1` pasó los dos criterios de ranking, pero su correlación incremental mediana fue 0,782, inferior a 0,80. No reclasificarla como aprobada.

| Señal | Intensidad (pb por unidad) | Semestres con ranking positivo | Diferencial artificial alto−bajo, pb (IC descriptivo 95 %) | Correlación incremental mediana | Diferencial con netos reales, pb |
|---|---:|---:|---:|---:|---:|
| Sin intervención | 0 | 2/7 | −2,33 [−5,82; +1,56] | No aplica | −2,33 |
| Latente | 5 | 4/7 | −0,41 [−3,64; +3,14] | 0,960 | −3,07 |
| Latente | 10 | 6/7 | +4,96 [+1,39; +8,70] | 0,960 | −3,44 |
| Latente | 20 | 7/7 | +16,14 [+11,67; +20,59] | 0,960 | −4,54 |
| Entrada return_1 | 5 | 3/7 | +0,34 [−3,68; +4,64] | 0,782 | −3,66 |
| Entrada return_1 | 10 | 6/7 | +8,10 [+4,52; +11,73] | 0,782 | −3,73 |
| Entrada return_1 | 20 | 7/7 | +24,97 [+21,59; +28,60] | 0,782 | −3,71 |

Son diferencias entre oportunidades hipotéticas de igual día y hora, no beneficios de cuenta. La intervención añade A*s al neto SELL y lo resta al BUY, sin cambiar ninguna entrada, precio o comisión. La señal es una función del embedding contemporáneo o del último valor disponible de la entrada en la ventana cerrada. Las constantes de normalización se estiman solo en TRAIN y se limita la señal a tres desviaciones. Se reajusta solo el ridge en copias de las etiquetas, con los mismos siete cortes, ventanas, costes y pesos del encoder que en 512/514. Se verifica la identidad de las siete cabezas originales y la purga antes de cada semestre. A=0 reproduce la puntuación real y el ranking archivado tanto en TRAIN como en los siete semestres posteriores. No se abrió 2023-H2 ni 2024.

El agregado incluye 4.766 orígenes comparables, 1.302 celdas y 45 grupos temporales. Los intervalos usan el remuestreo por bloques de 513; la correlación mide el cambio en el score respecto a A=0 frente al término plantado, no la precisión al pronosticar el mercado. Que la correlación incremental no cambie con A es esperable: para un diseño fijo el ridge es lineal en las etiquetas. El ranking total sí cambia con A porque el retorno real permanece en la etiqueta. Los efectos de 5 y 10 pb son sensibilidades, no umbrales de mercado.

**Interpretación y decisión.** La cabeza y el evaluador responden a una relación estable expresable en el embedding. La información de return_1 llega parcialmente a la cabeza; el resultado no identifica cuál módulo limita su recuperación ni descarta insuficiencia de datos. Con los mismos scores de A=20 y retornos reales, los dos diferenciales son negativos. No promover estas cabezas, variar volumen ni lanzar DEAP. Un contraste acotado para localizar la pérdida sería comparar la lectura actual con el mismo ridge al que se entrega además return_1 por una conexión directa, sobre las mismas filas y contra ambos targets. Eso probaría acceso a esa variable, no rentabilidad.

[Resumen](summary.csv), [resultados por cabeza](by_head.csv), [cortes, escalas y hashes](lineage.csv), [puntuaciones y etiquetas por oportunidad](scores.csv.gz). Reproducción en CPU: `python -m tools.role516_positive SRC509 JOBS509 BUNDLE CACHE511 CLOSURES WORK_PLAN MODELS512 OUT`. Los pesos de producción no se escriben.
