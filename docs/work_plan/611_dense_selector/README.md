# 611. Las horas ocupadas no mejoran consistentemente la apertura

Contraste cerrado, EURUSD H1. Actores heredados y representación congelada;
sólo se entrenaron dos ventajas continuas. Comparación principal después de
15.000 actualizaciones: sin escoger el mejor instante o la mejor semilla.
Validación cronológica 2024, 6.207 decisiones, 10.000 USD iniciales,
una posición, costes reales del modelo de ejecución y gestor 7 en ambos brazos.
No se puntuó 2025.

| Semilla | TRAIN planas / todas | Validación planas / todas | Diferencia neta USD | DD planas / todas | Órdenes planas / todas |
|---|---:|---:|---:|---:|---:|
| 7 | +220,81 / +350,09 % | −14,04 / −17,58 % | −353,50 | 18,96 / 20,23 % | 560 / 512 |
| 19 | +527,95 / +321,20 % | −24,51 / −21,70 % | +281,04 | 27,40 / 23,83 % | 591 / 565 |
| 43 | +364,03 / +540,64 % | −15,63 / −20,69 % | −505,83 | 20,33 / 25,00 % | 555 / 537 |

El diferencial medio todas menos planas fue −192,76 USD (mediana
−353,50). No son tres mercados independientes. En la única pareja favorable
(semilla 19), descontar la mejor diferencia semanal dejó +11,34 USD.
Los 24 checkpoints de los selectores tuvieron retorno negativo en validación.

**Contra qué se compara:** el actor 7 original con gestor 7 dio +14,92 %,
DD 4,67 %, 186 órdenes; 19 con gestor 7 dio −6,24 %, 271 órdenes;
19 con su propio gestor dio −3,24 %, 272 órdenes. En validación, los seis
selectores finales generaron entre −447,06 y +637,49 USD brutos, pagando
entre 1.758,44 y 2.041,75 USD en costes. El original 7 generó +2.182,71
brutos con 690,48 de costes. Ni los costes solos ni el conjunto extra de
4.489 horas explican por sí mismos la pérdida de desempeño.

**Interpretación y siguiente control:** no sustituir al actor 7 ni descartar
la tabla 610. La etiqueta valora cambiar una decisión y volver luego al 7;
el selector cambia todas las aperturas subsiguientes. Para diferenciar un
mal pronóstico de un problema al encadenar decisiones, medir las ventajas
predichas frente a las realizadas en intervención de un solo tick en 2024
con las mismas redes congeladas, y descomponer primera orden/continuación.
No elegir un umbral nuevo basándose en ese año.

**Reproducibilidad:** se autenticaron la tabla y el checkpoint y se verificó
la paridad de acciones originales en las 30.232 ventanas de ambos períodos.
Panel completo, sin reentrenar SAC/extractores. Los checkpoints NPZ contienen
sólo el cabezal; la identidad del encoder y la escala de salida están en
[RESULT.json](RESULT.json). Cada brazo consumió 1.920.000 presentaciones,
no ejemplos independientes. Hicieron falta una extracción GPU y seis
entrenamientos CPU en paralelo. No se reservó Dragon.

[Protocolo](PROTOCOL.md) · [Cuentas y costes](accounts.csv) · [Curvas por semilla](curves.png)

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /var/tmp/discrete-sac-probe-venv/bin/python tools/role611_selector.py "$(mktemp -d)" --jobs 6
```
