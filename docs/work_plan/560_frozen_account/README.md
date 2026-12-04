# 560. Las reentradas consumen el ahorro del cierre congelado

[Protocolo previo](PROTOCOL.md), `e6f4adb9`. EURUSD con pronosticos
cronologicos 477 y politica de entrada 550. Tres cuentas independientes por
ano: H mantiene hasta barrera/calendario; B usa el cerrador pero conserva
las entradas de H; F usa el mismo cerrador con la ranura disponible desde
la barra siguiente. USD 10.000 de saldo inicial por cuenta y por ano,
unidades = saldo actual x 0,1 x q x 50 / entrada ejecutada. Sin datos
nuevos, ajuste de pesos ni seleccion de margenes. Los controles de 551 se
reprodujeron; en las 1.155 entradas de F compartidas con 556 coincidieron
la barra de salida, el disparo y el delta a unidades equivalentes.

| Ano | Retorno H | Retorno B | Retorno F | DD H / F | Ordenes H / F | Cierres tempranos F | Saldo final F USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2021 | -13,70 % | -11,37 % | -23,10 % | 26,69 / 29,70 % | 388 / 472 | 48 | 7689,50 |
| 2022 | -19,00 % | +2,01 % | -12,68 % | 32,22 / 25,99 % | 405 / 630 | 227 | 8731,54 |
| 2023 | -5,60 % | -8,13 % | -13,52 % | 24,61 / 26,92 % | 428 / 753 | 357 | 8647,71 |

| Ano | Cierre sin reusar B-H USD | Reutilizacion F-B USD | Neto F-H USD | Entradas nuevas / desplazadas |
|---|---:|---:|---:|---:|
| 2021 | +233,17 | -1173,60 | -940,43 | 92 / 8 |
| 2022 | +2101,21 | -1469,65 | +631,57 | 250 / 25 |
| 2023 | -252,90 | -539,47 | -792,36 | 360 / 35 |

En los tres libros anuales, B-H suma +2081,49 USD, no los +1943,39 USD del
panel 555: este tenia otras entradas y unidades fijas. F-B suma -3182,71
USD y F-H -1101,22 USD. Son diferencias de tres cuentas anuales, no un
retorno compuesto. Reconciliacion exacta F-B: PnL de 702 entradas solo en F
(-3919,94 USD), menos PnL de 68 desplazadas (-862,14 USD), mas el cambio
de unidades de 1.153 entradas comunes (-124,91 USD). Las comunes tienen
identica salida y PnL por unidad. No interpretar las 702 como primeras
ordenes inmediatamente despues de cerrar: incluyen toda la secuencia alterada.

**Decision.** No promover el cerrador con reapertura libre. Comparar el
coste real modelado de las entradas exclusivas y su movimiento bruto
antes de intentar un filtro de reapertura. El resultado positivo de B en
2022 no justifica imponer una espera ajustada mirando ese ano.

[Cuentas, lados y aciertos](accounts.csv) · [Atribucion](bridge.csv) ·
[Libros completos](books.csv.gz). Drawdown sobre equity al cierre de barra;
no se afirma DD intrabar. Reproducir con `python -m tools.role560_frozen_account
SRC MARKET RECIPE FOLDS` (mismos archivos de 551).
