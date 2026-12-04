# 561. El movimiento de las entradas exclusivas no cubre la ejecucion

[Protocolo previo](PROTOCOL.md), commit `368a28d1`. Sobre los libros de
560, se aislaron exactamente las entradas de la cuenta libre F ausentes de
B (y de H). No todas son la primera orden despues de un cierre: incluyen
las entradas posteriores que la distinta ocupacion de la cuenta permitio.
Sin reentrenar, recalibrar ni cambiar ningun fill.

| Ano | Ordenes | Movimiento bruto USD | Spread | Deslizamiento | Comision | Swap firmado | PnL neto USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | 92 | -481,76 | 134,83 | 136,33 | 177,22 | -72,70 | -1002,85 |
| 2022 | 250 | -94,24 | 546,06 | 378,84 | 576,02 | -65,47 | -1660,64 |
| 2023 | 360 | +1029,41 | 752,48 | 587,35 | 878,10 | -67,93 | -1256,46 |
| Total | 702 | +453,41 | 1433,37 | 1102,53 | 1631,35 | -206,10 | -3919,94 |

El neto es bruto menos los tres cargos mas swap firmado. El coste neto es
4373,35 USD. Por unidades negociadas: +0,195 pips de movimiento frente a
1,877 pips de coste (1 pip = 0,0001). El bruto cubrio el 10,4 % del coste.
Hubo 339 ordenes ganadoras brutas, 299 netas: 40 compras dejaron de ganar.
Las 541 compras ganaron 1418,19 USD brutos y perdieron 2141,10 netos;
las 161 ventas perdieron 964,78 brutos y 1778,84 netos. El bruto de las
ventas fue negativo cada ano. No usar el signo agregado para prohibir un lado.

**Comprobacion.** Mismos indices, horas, cantidades, barreras y motivo
de salida. Para comparacion bid a bid, la entrada es el bid de apertura;
si la venta termino en barrera intrabar, la salida es el nivel de la barrera
ask menos el spread de esa vela. Para los gaps y salidas a mercado se usa
el bid de apertura de la vela de salida. Se rehicieron los dos precios de
ejecucion, cargos de ambos lados y financiacion por rollover. Se exigio
paridad por orden con el libro y por ano con F menos B de 560 en su
componente de entradas nuevas. No es el resultado de simular sin costes:
el spread y la penetracion requerida del TP tambien afectan que barrera se
ejecuta. No atribuirles un segundo coste monetario por ese efecto.

**Decision.** No adoptar reapertura libre ni cambiar comisiones del modelo.
La comision sola no explica el deficit y el movimiento bruto tampoco sostiene
la hipotesis los tres anos. Antes de imponer una espera, contrastar si la
informacion disponible al abrir distingue movimiento neto suficiente de
insuficiente: beneficio proyectado por el abridor frente a un presupuesto de
coste estimable en ese momento (no usar la hora, duracion ni razon de salida
realizadas). Mantener comparacion con las entradas comunes, no seleccionar
un umbral por lo ocurrido en estas 702.

[Totales por ano, lado y salida](summary.csv) · [Auditoria por orden](fills.csv.gz).
Reproduccion: `python -m tools.role561_reentry_costs MARKET RECIPE` con los
archivos de mercado y receta de 560. Costes simulados, no facturas de broker.
