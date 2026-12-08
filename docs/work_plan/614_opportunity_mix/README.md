# 614. El deterioro ocurre dentro de grupos comparables

Primeras órdenes adicionales: el actor 7 esperaba y uno de los seis
cabezales congelados de 611 abría BUY o SELL. Cuenta plana estándar de
10.000 USD, costes incluidos. Se reprodujeron exactamente los recuentos
y netos medios de primera orden de 613 antes de restringir el soporte.
No se reentrenó, no se ajustó una regla y no se evaluó 2025.

| Cuartiles por lado y cabezal | USD medios por primera orden |
|---|---:|
| TRAIN, sólo celdas comparables | +5,48 |
| Resultado TRAIN con las frecuencias de 2024 | +5,41 |
| Resultado realizado en 2024, mismas celdas | −2,91 |
| Cambio total 2024 menos TRAIN | −8,39 |

En la secuencia anterior, cambiar primero las frecuencias mueve el resultado
−0,07 USD; cambiar después el resultado dentro de celda aporta −8,32.
Como hay interacción, el reparto depende del orden. Promediando los dos
órdenes de sustitución, la mezcla aporta **+1,06** y el cambio interno
**−9,44 USD** (redondeo independiente). Los seis cabezales tienen cambio
interno negativo, entre −11,48 y −7,32 USD. La pérdida no se explica
por haber elegido más casos históricamente difíciles según estas tres
variables: lado, puntaje elegido y volatilidad previa.

| Rangos por variable | Cobertura TRAIN / 2024 | Mezcla USD | Dentro de celda USD | Total USD |
|---|---:|---:|---:|---:|
| Terciles | 100,0 / 99,9 % | +1,04 | −9,48 | −8,44 |
| Cuartiles (principal) | 99,5 / 99,8 % | +1,06 | −9,44 | −8,39 |
| Quintiles | 96,6 / 99,0 % | +0,76 | −9,13 | −8,38 |

Medias con igual peso por cabezal; la unidad no es una cartera ni hay seis
mercados independientes. En el panel principal se excluyeron 312 de 54.471
decisiones cabezal-hora en TRAIN y 30 de 13.296 en 2024. Una misma hora
puede contar para varios cabezales. El detalle de exclusiones, el promedio
de sus netos y las colas fuera del rango TRAIN están en la tabla por
cabezal. Al menos diez casos y cinco semanas por período en cada celda
usada; el soporte en rangos marginales no asegura idénticas condiciones
intracelda.

**Decisión:** no rebalancear los datos ni recalibrar los puntajes por estas
tres variables como solución principal. El hallazgo es compatible con
sobreajuste del selector en TRAIN, cambios del mercado no capturados por
la estratificación, o ambos; no los distingue. Antes de cambiar arquitectura,
conviene medir si elegir esas horas o ese lado añade valor frente a controles
sin puntaje de igual exposición, conservando período, horario y volatilidad.

[Protocolo](PROTOCOL.md) · [Umbrales TRAIN](train_edges.csv) · [Celdas](cells.csv) ·
[Por cabezal y exclusiones](heads.csv) · [Resumen](RESULT.json).

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /var/tmp/discrete-sac-probe-venv/bin/python tools/role614_mix.py "$(mktemp -d)"
```
