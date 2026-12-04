# 556. Transferencia del margen: mezcla y valor por banda

[Protocolo previo](PROTOCOL.md) en `1d53a2ed`. Los seis regresores, escaladores
y margenes de 555 permanecieron congelados. Se reprodujeron sus puntuaciones
en 8.805 turnos de evaluacion por brazo, sus primeras salidas y los USD de
calibracion y evaluacion. EURUSD, mismas 1.251 aperturas evaluadas,
sin reentrada, seleccion adicional ni consulta de 2024.

**Estado solo.** Unidad: USD netos frente a HOLD por apertura, incluidas las
sin turno. Cal = cuarto trimestre previo, eval = ano completo. Por eso
se comparan medias y no sumas. Los ultimos dos terminos suman el cambio
de medias antes de redondear.

| Ano | Cierres/aperturas cal -> eval | USD cal -> eval | Mezcla | Dentro de banda |
|---|---|---:|---:|---:|
| 2021 | 6/110 -> 32/405 | +3,20 -> +0,46 | +0,80 | -3,53 |
| 2022 | 33/98 -> 95/416 | +5,08 -> +5,04 | -1,88 | +1,85 |
| 2023 | 34/107 -> 150/430 | +3,02 -> -0,80 | +0,62 | -4,44 |

Se cuenta cada orden una sola vez: HOLD, primer cruce bajo o alto. El
limite entre los dos cruces es la mediana de los primeros cruces de cal.
No cambia que orden se cierra. La mezcla mide el efecto de la proporcion
en cada banda; el otro termino mide el cambio de su media ponderado por
la frecuencia media. Ambas expresiones son simetricas y suman el cambio
exacto. Todas las bandas tuvieron soporte en ambos periodos. No se comparan
bandas de modelos distintos como si tuvieran el mismo rango absoluto.

**2023.** Margen 0,13508 R y separacion de bandas 0,17518 R (R: riesgo
inicial de la orden). En la banda baja, la mediana de las puntuaciones fue
0,1541 R en cal y 0,1512 R en eval, pero el resultado medio por cierre paso
de +6,42 a -9,84 USD (+0,113 a -0,110 R). En la alta la mediana fue
0,2317 y 0,2347 R, y el resultado paso de +12,56 a +1,27 USD. En el ano,
48 cierres bajos sumaron -472,24 USD y 102 altos +129,26 USD. El total
es -342,98 USD. En unidades de riesgo el promedio global por apertura
fue positivo pero bajo: +0,0121 R en cal y +0,0047 R en eval. El promedio
de R no conserva necesariamente el signo de los dolares con riesgos en
dinero distintos. En 51 semanas evaluadas con aperturas, 21 aportaron,
29 restaron y una quedo a cero; extremos -312,35 y +479,10 USD.

**Brazo con pronosticos.** USD por apertura cal -> eval: 3,15 -> 1,05
(2021), 4,07 -> 1,53 (2022), 6,27 -> 0,12 (2023). El termino dentro de
banda fue -4,07, -2,37 y -6,31 USD. El hallazgo no es que el estacional
siempre perjudique: el valor observado en las bandas de calibracion no se
reprodujo. Solo hubo 6 cierres de estado en la calibracion de 2021 y 17
por banda en la de 2023. Esa misma calibracion habia servido para elegir el
margen: hay seleccion y variacion muestral, no una prueba de cambio causal
de regimen, ni igualdad exacta de puntuaciones o riesgo dentro de banda.

**Decision.** No elevar el margen para eliminar retrospectivamente la banda
baja ni promover el cerrador. Siguiente contraste propuesto: cuantificar la
estabilidad de la seleccion trimestral usando solo semanas de calibracion
(dejar una semana fuera cada vez, registrar margen, frecuencia de abstencion
y utilidad en semanas excluidas), contra margen congelado y HOLD. No usar
estos anos para buscar otra frontera a posteriori. El diagnostico de
estabilidad no reemplaza una confirmacion prospectiva.

[Transferencia](transfer.csv) · [Bandas](bands.csv) · [Descomposicion](decomposition.csv) ·
[Semanas](weeks.csv) · [Ordenes](ledger.csv.gz).
`python -m tools.role556_margin_transfer SRC MARKET RECIPE FOLDS`,
mismos insumos de 555. Las predicciones y R se expresan en unidades del
riesgo inicial, los USD son deltas de pares a unidades fijas.
