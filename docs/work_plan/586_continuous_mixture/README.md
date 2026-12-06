# Transferencia a una trayectoria unica, USDJPY H6

**Decision:** conservar la mezcla continua como referencia de investigacion.
Mejora el movimiento H6 frente al original, pero no conserva toda la
ventaja ni las proporciones de las ventanas independientes. No iniciar SAC.

2018-20 son los unicos donantes; 2021, dentro de TRAIN, aporta el calendario
observado y el contraste. 24 semillas, 5.892 barras por cinta, 1.010
origenes H6 identicos a 583. No se rellenan huecos ni se generan nuevas
horas de mercado. Cada solapamiento lee exactamente la misma cotizacion.

| Mediana entre semillas; W1 en pb, menor es mejor | Original | Continua, primera solicitud | Misma regla sin clase | Prioridad a historicos |
|---|---:|---:|---:|---:|
| Movimiento bruto H6 | 3,677 | 2,803 | 3,815 | 2,514 |
| Por hora y volatilidad, celdas comunes en 586 | 12,695 | 11,278 | 12,237 | 10,618 |
| Excursion favorable BUY | 3,633 | 1,619 | 1,777 | 1,080 |
| Excursion adversa BUY | 5,009 | 2,513 | 4,195 | 1,186 |
| Excursion favorable SELL | 5,076 | 2,665 | 4,305 | 1,402 |
| Excursion adversa SELL | 3,553 | 1,480 | 1,707 | 1,038 |

- **Robustez:** delta pareado de la continua primaria menos el original:
  -0,965 pb; IC semanal descriptivo 95% [-1,603; -0,005]. Frente a la
  mezcla independiente de 583 (2,401 pb), empeora +0,709 [+0,034; +1,157].
  Contra el placebo continuo mejora -0,960 [-1,393; -0,062]. Son distancias
  de distribuciones, no beneficio. Remuestreo conjunto de 52 semanas.
- **Por que no persisten las cuotas:** se solicitaron 365/91/149/405
  interiores/entre ternas/parciales/sin cobertura. En la primaria quedaron
  en promedio 118,9/19,8/23,6/60,6 ventanas atribuibles a una sola fuente
  continua de esas clases y **787,1 compuestas**. Una mediana de 224
  solicitudes retuvo exactamente las siete barras previstas. No contar
  ventanas compuestas como donantes puros.
- **Cotizaciones y dependencia:** no hubo OHLC inadmisibles. En uniones
  fisicamente contiguas, la mediana del P95 del salto bid de cierre a apertura
  fue practicamente cero tanto en la primaria como en el real a esas horas.
  P95 del spread de apertura 1,29 vs 1,16 pb real. Autocorrelacion lag 1 de
  retornos absolutos: 0,251 original, 0,227 primaria, 0,184 real; de
  retornos firmados: -0,038, -0,036, -0,022 respectivamente.
- **Indicadores:** para original y primaria, los 66 se recalcularon en la
  cinta completa con los productores fijados de 547. El prefijo hasta la
  mitad coincide exactamente en las 24 semillas. 5.538 filas conjuntas
  finitas por semilla. Mediana entre semillas de la mediana W1/IQR real
  entre columnas: 0,237 original vs 0,213 primaria. Mejoran 38/66 en delta
  mediano pareado. EMA200 aun difiere en 3,32 IQR; es una medida sensible
  al nivel de precios, no evidencia aislada de un indicador defectuoso.
- **Sensibilidad:** dando prioridad al historico se usaron 1.619,5 barras
  reales de mediana en vez de 1.062. Contra su propio placebo, con la misma
  cantidad de barras reales por semilla, 2,514 vs 4,297 pb; mejor en 23/24.
  El P95 del spread en sus uniones es 1,47 vs 2,20 pb real. No seleccionar
  esta variante como ganadora de produccion por un solo panel.

**Siguiente:** definir la mezcla sobre bloques horarios no superpuestos
antes de crear los origenes H6; usar la estructura de rachas y coberturas
de ajuste, no el calendario de ventanas etiquetadas de 2021 para ubicar
los reemplazos. Despues medir las cuotas y la dependencia emergentes con
el mismo panel y estos controles, antes de ampliar a cuatro anos.

[Protocolo](PROTOCOL.md), [cintas y excursiones](586.json),
[66 indicadores](587.json), [intervalos](588.json), [procedencia y uniones](589.json).
Cola 569; pruebas en `tests/test_role586_continuous.py`. Las cintas y hashes
por semilla quedan en el estado de 586; no se publican duplicados de precios.
