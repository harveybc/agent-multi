# 552. El cerrador recibía pronósticos antes de la mayoría de los stops

EURUSD 2020-2023, 1.666 aperturas efectivas de 550, destinos pasivos y
unidades de 551. [Protocolo previo](PROTOCOL.md) `9935461a`. Simulación
horaria con costes completos, sin cambios a la política ni al predictor.
Se exigió recuperar el primer disparo exacto en los 45 cierres y ningún
disparo antes de ninguna otra salida. Los destinos pasivos se usaron
para agrupar resultados, no para decidir si cerrar.

| Destino pasivo SL | Sin turno | Con turno, sin pronóstico | Con pronóstico, sin cierre | Cierre temprano | Total |
|---|---:|---:|---:|---:|---:|
| 2020 | 53 | 1 | 208 | 4 | 266 |
| 2021 | 48 | 0 | 200 | 3 | 251 |
| 2022 | 58 | 0 | 181 | 9 | 248 |
| 2023 | 56 | 0 | 196 | 6 | 258 |
| Total | 215 | 1 | 785 | 22 | 1.023 |

Los 215 sin turno tocaron el SL en la propia vela de entrada. Un SL intrabar
posterior sí deja consultar al agente al abrir esa barra, salvo calendario
o gap prioritario. En 807 posiciones hubo al menos un informe utilizable;
sólo 22/807 (2,73 %) dispararon. En las 785 sin disparo se consultaron 5.342
informes (mediana 4 por posición): en 784 posiciones ningún valor previsto
alcanzó el SL, y en la restante un informe lo alcanzó después de proyectar
el TP a un horizonte más corto. Son posiciones e informes, no ejemplos
independientes. No demuestra que un SL fuera predecible desde la entrada.

**Falsas alarmas.** De los 17 cierres que cortaron un TP, el primer cruce
previsto del SL se encontraba a 48 h en 16, a 24 h en uno. Diez eran SELL
(-1.198,99 USD) y siete BUY (-268,54 USD). El horizonte indica qué salida
del predictor disparó la orden, no cuánto faltaba realmente para el TP.
De los 22 SL evitados, 16 también se dispararon por 48 h: quitar esa salida
eliminaría avisos útiles y dañinos. Los 38 disparos a 48 h incluyen además
seis salidas con destino calendario.

**Decisión.** No variar el reloj ni un umbral basándose en este diagnóstico.
Antes de reentrenar, comparar en las mismas decisiones y horizontes:
cambio estacional predicho, cambio estacional ideal, cambio de precio
al final de cada horizonte y excursión intrabar ejecutable. Así se puede
separar error predictivo, diferencia de objetivo estacional/precio y toque
de barrera que un valor final no describe. Los futuros sólo como diagnóstico,
con soporte común explícito, nunca para la estrategia operativa.

[Por año y destino](clock.csv) · [Horizonte de los disparos](fires.csv) ·
[Detalle por orden](positions.csv.gz). Reproducción:
`python -m tools.role552_exit_clock SRC MARKET RECIPE FOLDS` (mismos insumos
de 551). Se validaron hashes, alineación al cierre horario, libro y pares.
