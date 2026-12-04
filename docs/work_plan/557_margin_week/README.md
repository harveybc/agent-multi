# 557. Retirar una semana de calibracion cambia el signo del ultimo bloque

[Protocolo previo](PROTOCOL.md), commit `80e19483`. Se reprodujeron los
seis margenes, libros de calibracion y deltas de 555/556 antes de omitir
semanas. 40 semanas activas y 315 aperturas distintas, compartidas entre
dos brazos (80 selecciones). El ano de la primera columna es el que
seguia a la calibracion, no el periodo puntuado. Sin reentrenamiento,
reinversion, datos de evaluacion para seleccionar ni operaciones nuevas.

| Modelo para | Brazo | Margen completo R | Semanas con otro margen | Ordenes con decision distinta | Cierres completo / omitido | USD completo | USD omitido |
|---|---|---:|---:|---:|---:|---:|---:|
| 2021 | estado | 1,0904 | 0/14 | 0/110 | 6/6 | +352,18 | +352,18 |
| 2022 | estado | 0,2083 | 4/13 | 10/98 | 33/32 | +497,56 | +251,09 |
| 2023 | estado | 0,1351 | 6/13 | 14/107 | 34/22 | +322,65 | -772,62 |
| 2021 | estado + estacional | 0,7882 | 1/14 | 1/110 | 12/11 | +346,21 | +307,84 |
| 2022 | estado + estacional | 0,2912 | 4/13 | 12/98 | 39/36 | +398,56 | -106,99 |
| 2023 | estado + estacional | 0,1574 | 5/13 | 8/107 | 49/50 | +671,13 | +237,88 |

Cada USD es el ahorro o coste incremental de cerrar frente a mantener las
mismas unidades hasta SL/TP/calendario. Completo selecciona usando el
trimestre entero, incluida la semana puntuada. Omitido evalua cada orden
una vez con el margen que resulto sin su semana. La purga temporal adicional
no elimino informes en este panel. Ninguna seleccion eligio abstencion
total, aunque algunas semanas no tuvieron cruces del margen.

**Estado, cuarto trimestre de 2022.** Las seis omisiones que cambiaron la
decision subieron el margen desde 0,1351 R a 0,2416-0,4021 R. Doce cierres
pasaron a HOLD y dos se retrasaron; ningun HOLD paso a cierre. La diferencia
de -1.095,27 USD se repartio entre esas seis semanas; la mayor fue 2022-W47
(-263,90 USD). El trimestre previo a 2021 fue estable bajo esta perturbacion
pero solo tuvo seis cierres. No confundir estabilidad de umbral con potencia.

**Decision.** El margen que maximiza USD en un solo trimestre es sensible a
la muestra en ambos brazos. No promoverlo ni buscar un nuevo margen mirando
los tres anos ya evaluados. Este es un diagnostico de influencia, no un
backtest prospectivo: parte de las semanas del complemento son posteriores
a la excluida. Si se contrasta la seleccion secuencial, usar solo semanas
ya liquidadas antes de puntuar la siguiente y explicitar la cobertura de
arranque; mantener HOLD y el cerrador congelado como controles.

[Resumen](summary.csv) · [Umbrales y resultados por semana](weeks.csv) ·
[Decisiones y USD por orden](orders.csv.gz). Reproduccion:
`python -m tools.role557_margin_week SRC MARKET RECIPE FOLDS` con los insumos
de 555. La semana ISO se determina por apertura en UTC, no por fecha del cierre.
