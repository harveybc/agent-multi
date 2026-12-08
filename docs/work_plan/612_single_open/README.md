# 612. El fallo de apertura ya existe en una sola decisión

Validación 2024, 6.207 horas, seis cabezales finales de 611 sin reentrenar.
El control es mantener la decisión del actor 7 en el mismo estado; el
tratamiento sólo sustituye esa primera decisión. Desde el tick siguiente
ambos usan 7 hasta la liquidación semanal. Se reprodujeron exactamente
las seis cuentas encadenadas de 611 y se reconcilió la rama nativa contra
el saldo real de su propia trayectoria al cierre de cada ventana.

**Estado de cuenta real simulado.** El actor 7 estaba plano en 5.071 horas,
y en 3.776 se podían abrir ambos lados. En USD medios por sustitución
ejecutable que cambia el comando de 7:

| Entrenamiento | Semilla | Cambios | Primera orden | Posterior | Neto frente a 7 |
|---|---:|---:|---:|---:|---:|
| Planas | 7 | 1.952 | −3,20 | −1,86 | −5,06 |
| Todas | 7 | 1.746 | −5,13 | −1,57 | −6,69 |
| Planas | 19 | 2.078 | −3,54 | −1,07 | −4,62 |
| Todas | 19 | 1.939 | −4,30 | −1,16 | −5,46 |
| Planas | 43 | 1.826 | −2,55 | −1,13 | −3,68 |
| Todas | 43 | 1.657 | −3,93 | −1,29 | −5,21 |

Los seis perjudicaron la primera orden media **y** la continuación media.
Los comandos adicionales de apertura cuando 7 esperaba fueron 1.541–1.968
por cabezal y su efecto neto medio fue negativo en los seis. De los 24
promedios por cabezal y trimestre (incluyendo los acuerdos como cero), 23
fueron negativos. No son 24 observaciones independientes.

**Misma definición que las etiquetas.** Desde 10.000 USD planos fueron
ejecutables 4.912 horas. Cuando propusieron abrir en lugar de esperar,
los seis estimaron ventajas medias de +5,09 a +6,72 USD; las ventajas
realizadas por esos mismos comandos fueron de −6,22 a −2,66 USD.
Las correlaciones predicción/ventaja realizada fueron −0,007 a +0,031
entre lados y cabezales. En 11 de las 12 combinaciones el RMSE superó al
de pronosticar siempre ventaja cero. Sólo todas/43 BUY lo mejoró
ligeramente (42,48 frente a 42,63 USD); no justifica seleccionar esa red.

**Interpretación.** La mala clasificación económica de aperturas se observa
antes de encadenarlas, incluso en el estado estándar de entrenamiento.
No descarta efectos adicionales de encadenamiento ni demuestra si la
causa última es representación, entrenamiento o cambio de distribución.
No convertir estas medias en P&L acumulado: las ventanas se solapan y
las ramas aisladas reutilizan capital. Conservar al actor 7 como referencia,
no promover ni ajustar umbrales a 2024. Siguiente diagnóstico: con pesos
existentes, contrastar en TRAIN y por bloque la predicción con las dos
partes del target (orden inicial y continuación), para localizar qué
relación se aprende allí y no se conserva.

[Protocolo](PROTOCOL.md) · [Métricas](RESULT.json) ·
[Ramas por hora](branches.csv.gz) · [Predicciones congeladas](predictions.csv.gz).

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /var/tmp/discrete-sac-probe-venv/bin/python tools/role612_single.py "$(mktemp -d)"
```
