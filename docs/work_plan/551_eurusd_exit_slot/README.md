# 551. Cierre temprano EURUSD: separar salida y uso de la ranura

[Protocolo](PROTOCOL.md), fijado en `2b6ab656`. Se reprodujeron las
1.666 órdenes de 550, cuatro años de pronósticos archivados, perfil completo.
En las 1.621 sin salida discrecional el replay pasivo devolvió el mismo
tick, motivo y neto. En las 45 restantes el delta individual coincidió con
el contrafactual archivado (tolerancia absoluta USD 1e-8).

| Año | Cierres útiles / perjudiciales | Delta pareado USD | H: mantener | B: cerrar sin reutilizar | A: original | B-H (pp) | A-B (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2020 | 4 / 0 | +201,64 | -50,07 % | -48,56 % | -47,20 % | +1,51 | +1,37 |
| 2021 | 5 / 9 | -232,11 | -13,70 % | -15,35 % | -19,06 % | -1,65 | -3,71 |
| 2022 | 9 / 7 | -359,66 | -19,00 % | -20,97 % | -21,41 % | -1,97 | -0,43 |
| 2023 | 6 / 5 | +32,66 | -5,60 % | -5,69 % | -7,68 % | -0,09 | -1,99 |

**Aperturas efectivas, unidades fijas.** Los 22 SL evitados ahorraron
USD 1.071,45; los 17 TP interrumpidos costaron USD 1.467,53; las seis
salidas que habrían vencido por calendario aportaron USD 38,61. Neto de
cerrar: -357,47 USD en estos pares, no un retorno invertible. En 2022
cinco SELL que habrían llegado al TP explican -955,05 USD. La frecuencia de
aciertos no refleja la magnitud. El cerrador sólo intervino en 22 de 1.023
órdenes cuyo destino pasivo era algún SL; este denominador incluye stops
inmediatos y gaps y no mide por sí solo la capacidad de detección.

**Cuentas ejecutables.** Cada cuenta parte de USD 10.000 cada año. B sólo
admite los ticks de entrada de H, que a su vez se obtienen sin cierres
discrecionales. Se comprobó que B y H comparten todas sus entradas,
barreras, lados y fracciones de tamaño, aunque el saldo y las unidades
evolucionan independientemente. A-B incluye oportunidades ganadas y
desplazadas y cambios de tamaño posteriores: no es el PnL de sumar las
órdenes adicionales. El delta pareado usa las unidades y las aperturas de
A; no tiene por qué coincidir con B-H, como se observa en 2023.

**Decisión.** Cerrar y liberar la ranura sólo mejoró el retorno frente a H
en 2020; ni A ni H fueron rentables en ninguno de estos años. No promover
la política ni atribuir el problema sólo al cerrador. Antes de entrenar o
cambiar umbrales, separar las pérdidas por aperturas con SL inevitable antes
de la primera decisión permitida, sin pronóstico disponible a tiempo, y con
pronóstico pero sin disparo. Revisar los TP cortados con los mismos relojes.

[Pares por orden](pairs.csv.gz) · [Cuentas y entradas desplazadas](accounts.csv) ·
[Años](annual.csv) · [Lado y destino](destinations.csv).
Reproducción: `python -m tools.role551_exit_slot SRC MARKET RECIPE FOLDS`
con los mismos cuatro argumentos de 550. Sin entrenamiento ni datos nuevos.
