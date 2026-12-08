# 613. Lo que menos se conserva es la selección de la primera orden

Los seis cabezales finales de 611, sin reentrenar, predicen la ventaja
total de abrir BUY o SELL frente a esperar un tick y volver a 7. No hay
una salida aprendida por componente. En 19.197 horas ejecutables de TRAIN
y 4.912 de 2024, medimos qué partes del resultado realizado se asocian con
la puntuación. Cuenta plana estándar de 10.000 USD, costes incluidos.

| Si el puntaje sube una desviación estándar | Primera orden | Continuación | Ventaja total | Correlación puntaje/total |
|---|---:|---:|---:|---:|
| TRAIN 2020–2023 | +8,57 USD | +0,49 USD | +9,06 USD | 0,229 |
| Validación 2024 | +0,98 USD | −0,42 USD | +0,56 USD | 0,013 |

Media de las pendientes de 12 series (6 cabezales × 2 lados), calculadas
dentro de cada período. Aproximadamente 89 % de la caída en la pendiente
total corresponde a la primera orden. No es una fracción de varianza
explicada ni una atribución causal de las pérdidas. En BUY, la pendiente de
primera orden cae de +8,35 a +0,67; en SELL, de +8,78 a +1,28. Al usar
sólo las horas en que 7 estaba plano, el resultado es similar: +10,04 a
+0,95 USD para la primera orden.

**Qué implicó para las aperturas adicionales.** En horas donde 7 habría
esperado, medias por apertura, dando igual peso a cada cabezal:

| Período | Predicho | Primera orden | Continuación | Neto frente a esperar |
|---|---:|---:|---:|---:|
| TRAIN | +5,95 | +5,53 | +0,30 | +5,83 USD |
| Validación | +5,97 | −2,93 | −1,65 | −4,58 USD |

La media de netos de los seis fue positiva en 16/16 trimestres de TRAIN,
negativa en 4/4 de 2024 (−4,96, −5,43, −3,68, −4,48 USD). No todos
fallan de la misma forma: en 2024-Q2 la primera orden media aportó +0,11
USD y la continuación −5,54; en Q3 fueron −6,55 y +2,87. Trimestre por
fecha de decisión; las ventanas se solapan, y las semillas y lados no
son réplicas independientes.

**Decisión:** no hay base para eliminar la continuación de la etiqueta
como solución principal ni para recalibrar en 2024. El fallo de selección
de la primera orden en validación pesa más; TRAIN es in-sample y esta
descomposición no identifica su causa última. Siguiente control económico
sin entrenamiento: comparar el resultado de la primera orden en celdas
comunes de lado, puntaje y volatilidad causal con cortes fijados en TRAIN;
separar cambios en frecuencia de las celdas de cambios de resultado dentro
de las mismas, con cobertura explícita. Sin promoción.

[Protocolo](PROTOCOL.md) · [Asociación por lado y trimestre](association.csv) ·
[Aperturas adicionales](added_opens.csv) · [Resultados](RESULT.json) ·
[Puntajes de TRAIN](train_scores.csv.gz).

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /var/tmp/discrete-sac-probe-venv/bin/python tools/role613_parts.py "$(mktemp -d)"
```
