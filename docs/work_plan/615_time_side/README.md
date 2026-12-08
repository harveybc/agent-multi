# 615. Elegir el lado conserva valor relativo, no basta para abrir

Seis cabezales de 611, sin cambios. Se evaluó la primera orden de las
aperturas adicionales donde 7 esperaba, con costes y cuenta estándar de
10.000 USD. El control redistribuye exactamente las mismas cantidades de
BUY, SELL y NOP dentro de año/trimestre, día, hora UTC y cuartil causal
de volatilidad. Misma cantidad de órdenes, no necesariamente iguales
unidades ni duración. Se calcula la esperanza de todas las permutaciones,
no el resultado de una única asignación aleatoria.

| USD por primera orden (media de seis cabezales) | TRAIN 2020–2023 | Validación 2024 |
|---|---:|---:|
| Sin puntaje: horas y lados redistribuidos | −0,91 | −5,21 |
| Horas del selector, lados redistribuidos | +1,29 | −4,40 |
| Horas y lados del selector | +5,53 | −2,93 |
| Aporte de elegir hora | +2,20 | +0,81 |
| Aporte adicional de asignar lado | +4,24 | +1,47 |
| Ventaja total frente al control | +6,44 | +2,28 |

Por separado, en el espejo que invierte **todas** las órdenes en las
mismas horas, 2024 da −6,30 USD, frente a −2,93 del selector: +3,37 USD
relativos. En TRAIN el diferencial era +19,62. El espejo cambia los
recuentos BUY/SELL y no es la estimación con mezcla de lados fija.

En 2024 los seis superaron el control pareado de exposición en el
promedio anual, pero el diferencial medio por trimestre fue +2,68,
+4,09, +2,74 y −0,26 USD en Q1–Q4. Con terciles y quintiles la ventaja
anual fue +2,57 y +2,14. Ninguna apertura seleccionada quedó fuera por
falta de volatilidad o sus límites. No todas tenían alternativas: en
cuartiles, en 2024 el 79,3 % de las órdenes estaba en grupos con al menos
una hora no elegida, y el 53,2 % en grupos con ambos lados elegidos.
El resto permanece en el total y aporta cero al contraste que no puede
variar. Los estratos y las ventanas no constituyen réplicas independientes.

**Decisión:** no usar los cabezales como permiso para abrir cuando 7
espera. Hay evidencia descriptiva de que asignar el lado aporta más que
elegir la hora en este panel, pero no cubre la pérdida del control en 2024.
Esto no demuestra que el lado mejore al del actor 7 en sus propias entradas.
El siguiente contraste acotado sería conservar sus aperturas como referencia
y probar sólo el cambio de lado sobre sus horas, sin permitir aperturas
adicionales. Sin promoción, ajuste ni datos de 2025.

[Protocolo](PROTOCOL.md) · [Resultados](RESULT.json) ·
[Por cabezal y trimestre](heads.csv) · [Celdas y soporte](cells.csv.gz).

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /var/tmp/discrete-sac-probe-venv/bin/python tools/role615_time_side.py "$(mktemp -d)"
```
