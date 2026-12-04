# 559. Reentrenar el cerrador cada semana, sin recalibrar el margen

[Protocolo previo](PROTOCOL.md) en `4df7b22a`. Mismos 1.251 fills EURUSD
y 8.805 turnos de 555. Dos brazos, cada uno con pesos originales o refit
semanal. El margen y el escalador son los originales en ambas versiones.
La primera semana de cada ano reproduce coeficientes e intercepto originales;
cada lunes siguiente solo se incorporan ejemplos de ese ano ya liquidados
antes del corte (desenlace pasivo, no salida anticipada). Se mantiene el
fit anterior completo, y Q4 sigue reservado al margen original. Ridge SVD
alpha=1; sin epocas ni paciencia. Hasta 3.105/2.826/2.730 turnos nuevos al
ultimo ajuste de 2021/22/23. No se reentreno ningun predictor estacional.

| Ano | Estado fijo | Estado refit | Estacional + estado fijo | Estacional + estado refit |
|---|---:|---:|---:|---:|
| 2021 | +188,22 | -392,87 | +423,84 | +593,24 |
| 2022 | +2098,15 | +1850,24 | +634,66 | +1180,03 |
| 2023 | -342,98 | -645,91 | +52,42 | -531,29 |
| Total USD vs HOLD | +1943,39 | +811,47 | +1110,92 | +1241,98 |

**Interpretacion.** A precios, costes y unidades fijas, el refit de estado
resta -1131,92 USD al congelado (257 vs 277 cierres); intervalo pareado
semanal descriptivo 95 % [-2445,88; +136,13]. En el combinado, 327 vs 412
cierres y +131,06 USD de diferencia [-1794,66; +2064,72]. Ninguno demuestra
una mejora estable. No confundir USD ahorrados respecto a HOLD con
rentabilidad de una cuenta.

En 2021 el estado baja el RMSE en R de 1,701 a 1,605 pero pasa de 32
cierres a 4. En el combinado baja el RMSE en los tres anos, aun cuando
en 2023 pierde 583,71 USD frente al congelado. El error de todos los
turnos no mide la utilidad en el primer cruce del margen.

**Decision.** Cerrar estos dos ensayos de adaptacion semanal del cerrador;
no recalibrar ni promover el refit. El resultado no prueba nada sobre
reentrenar el predictor de mercado. El siguiente control economico util
es ejecutar el cerrador congelado del brazo principal con una sola ranura,
reapertura y saldo dinamico frente al HOLD de la misma politica de entrada:
los pares superpuestos y a unidades fijas de 555 no responden esa pregunta.
No iniciar otro barrido.

[Resumen](summary.csv) · [Versiones por lunes](weights.json) · [Muestras,
actividad y netos semanales](weeks.csv) · [Ordenes](orders.csv.gz) ·
[Intervalos](intervals.csv). La misma reconciliacion de fills contra 556
y el mismo remuestreo por semanas de 558 (153 semanas activas, 10.000
remuestras por ano en cada replica estratificada, semilla 554).
Reproduccion: `python -m tools.role559_weekly_closer_refit SRC MARKET RECIPE FOLDS`
con los argumentos de 555.
