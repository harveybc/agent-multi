# USDJPY H6: resultado de la mezcla por cobertura

**Decision:** conservar la mezcla como referencia para ventanas. Antes de
producir historia para SAC, debe sobrevivir el traslado a una cinta unica
sin contradicciones entre ventanas solapadas ni reinicios de indicadores.

Las 1.891 ventanas de 2018-20 fijaron las cuotas; 2021 interno a TRAIN
solo aporto el calendario, el soporte comun y la referencia de evaluacion.
De 1.010 origenes por semilla: 365 sinteticos interiores, 91 sinteticos
entre ternas, 149 reales parcialmente cubiertos y 405 reales sin cobertura.
Los 554 reemplazos usan 408-437 donantes distintos por semilla. No son
554 observaciones nuevas independientes. Orden, precios y protocolos
originales permanecen fijos. El control sin clase usa los mismos
emplazamientos y la misma hora de semana; cambia como se elige el donante.

| W1 mediana, pb; menor es mejor | Original | Mezcla por clase | Mezcla sin clase | Solo bloques reales |
|---|---:|---:|---:|---:|
| Movimiento H6, global | 3,677 | 2,401 | 3,614 | 4,393 |
| Movimiento H6, por hora y volatilidad | 12,767 | 11,028 | 11,091 | 11,359 |
| Excursion favorable BUY | 3,633 | 0,943 | 1,203 | 1,146 |
| Excursion adversa BUY | 5,009 | 1,951 | 3,738 | 3,325 |
| Excursion favorable SELL | 5,076 | 2,055 | 3,851 | 3,433 |
| Excursion adversa SELL | 3,553 | 0,935 | 1,183 | 1,324 |

La mezcla mejora el W1 global frente al original en 21/24 semillas y frente
al control sin clase en 24/24. Mediana de diferencias pareadas contra el
original: -1,593 pb (IC semanal 95% [-2,454; -0,558]); contra mezcla sin
clase: -1,222 [-1,573; -0,180]; contra solo reales: -1,898 [-2,223;
+0,090]. Este ultimo control vence en el segundo trimestre. No afirmar
superioridad concluyente sobre historia real. En el resultado condicionado
solo se puntuan las celdas comunes (811-825 de 830 ventanas con pasado).
Las cuatro excursiones mejoran contra el original en las 24 semillas;
las medidas favorables/adversas entre lados estan relacionadas, no son
cuatro ensayos independientes.

**Limites:** H6 de apertura a apertura, no P&L de cuenta. Extremos bid/ask
horarios, no orden de toque dentro de una misma vela. Ningun resultado aqui
autoriza usar los extremos futuros como entrada. No se uso VALIDATION ni TEST.
Los intervalos remuestrean 52 semanas observadas; las semillas no son anos
de mercado. La referencia y las proporciones no se ajustaron a los resultados.

**Siguiente:** construir la misma mezcla en una cinta continua. Comprobar
velas y spread en uniones, cuotas efectivamente obtenidas en H6, excursiones,
autocorrelacion, y las 66 entradas recalculadas causalmente; contrastar con
esta referencia de ventanas antes de cualquier entrenamiento.

[Protocolo](PROTOCOL.md), [583: ventanas y semillas](583.json),
[584: trimestres e intervalos](584.json), [585: excursiones](585.json).
Cola 569, IDs 583-585; pruebas en `tests/test_role583_window_mixture.py`.
