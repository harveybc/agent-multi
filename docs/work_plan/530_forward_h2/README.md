# 530. USDJPY H6: el margen sobre persistencia se estrecha

**5/5 cabezas superaron ambos controles en el segundo semestre de 2020 sin cambiar un peso.** La ventaja media frente a persistencia cayó de 5,95 % en el primer semestre a 0,98 % en el segundo. La dispersión entre semanas es mayor que el ahorro medio en este último corte. Esto mide el incremento estacional, no el precio ejecutable ni el rendimiento de una cuenta.

| Corte | Orígenes comunes | MAE persistencia | MAE cabeza 523 | MAE medio de las cinco cabezas | Mejora vs. persistencia |
|---|---:|---:|---:|---:|---:|
| 2020-S1 (archivo 526) | 1.080 | 0,154618 | 0,150020 | 0,145426 | 5,95 % |
| 2020-S2 | 1.149 | 0,117419 | 0,117137 | 0,116271 | 0,98 % |

Ahorro absoluto S2 frente a persistencia: **0,001148**, IC descriptivo semanal 95 % [−0,007041; +0,009242]. Frente a 523: **0,000866** [−0,003478; +0,005051]. Las cinco pérdidas se promedian por origen; las 27 semanas son los bloques de remuestreo, no cinco mercados por tener cinco cabezas. No sumar los porcentajes mensuales: el resultado semestral se calcula directamente sobre todas las filas.

| Mejora relativa media vs. persistencia | Jul | Ago | Sep | Oct | Nov | Dic |
|---|---:|---:|---:|---:|---:|---:|
| 2020 | +1,11 % | +6,30 % | −0,39 % | +16,86 % | −16,22 % | −2,94 % |

**Cobertura y controles:** 1.944 filas de sesión, 1.311 con ventana admisible y señal registrada, 1.149 evaluables. Faltaba el timestamp de destino para 157; otras cinco no maduraban dentro del corte. Sin imputación. Mismos hashes de datos, encoder y cabezas que 526; reproducción exacta de los cinco pronósticos de 525 en los 2.184 orígenes de 2019. No se usó la variante de 65 ni se ajustaron filtros, umbrales o semillas.

**Decisión:** pasa el criterio primario y secundario de signo en el semestre, no acredita una ventaja estable mes a mes. Conservar 66 como referencia de pronóstico. Antes de invertir en otro entrenamiento, separar con los pronósticos ya archivados cuánto error corresponde a predecir la dirección equivocada y cuánto a exceder la amplitud observada; publicar todos los meses, no solo los extremos. No recalibrar sobre este corte.

[Protocolo previo](PROTOCOL.md) (`0bf93364`), [resumen por cabeza](summary.csv), [por mes](months.csv), [auditoría de cobertura, pesos e intervalos](audit.json), [predicciones antes de unir etiquetas](signals.csv.gz) y [filas evaluadas](evaluated.csv.gz). Reproducción: mismo comando CPU de [526](../526_frozen_forward/README.md) con otro directorio de salida y `--semester 2020-H2`.
