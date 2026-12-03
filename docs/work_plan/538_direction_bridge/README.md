# 538. Pronosticar la dirección estacional no bastó para acertar el lado de la orden

[Protocolo](PROTOCOL.md) registrado en `eca148bb`. Atribución histórica de USDJPY H6, no una segunda muestra: son exactamente los mismos 58 trades de [537](../537_consensus_open/README.md), sobre 10.000 USD de nominal fijo. La comparación une por timestamp, *después* de determinar cada acción, el signo estacional observado en el archivo 508. Las 45 abstenciones quedan fuera de los trades; las 53 ventanas no disponibles no son abstenciones. No hubo reentrenamiento, simulación de otro horario ni órdenes reales.

| Período | Orden acierta estacional | Estacional observado acierta mid | Orden acierta mid | Gana al bid/ask | Gana tras 0,80 pb | Neto USD |
|---|---:|---:|---:|---:|---:|---:|
| Ene–jun 2022 | 21/32 | 18/32 | 13/32 | 13/32 | 11/32 | −117,64 |
| Jul–dic 2022 | 14/26 | 18/26 | 12/26 | 12/26 | 12/26 | +228,06 |
| Año | 35/58 | 36/58 | 25/58 | 25/58 | 23/58 | +110,42 |

**Por qué 35 y 36 no producen 35 aciertos de precio.** En 19 casos acertaron ambos pasos y en 6 fallaron ambos, dando la dirección correcta por cancelación. En 16 el modelo acertó la estacionalidad pero esta apuntó contra el precio; en 17 la estacionalidad apuntó bien pero el modelo la pronosticó al revés. No hubo empates ni faltaron etiquetas. En los NOP, la estacionalidad observada coincidió con el precio en 29/45; eso no es desempeño de una orden que el modelo no pidió.

**Importa la magnitud, no solo la frecuencia.** Los 25 aciertos sumaron +976,21 USD brutos (media +39,05); los 33 fallos, −801,73 USD (media −24,29). En S1 el acierto medio fue +21,25 y el fallo −19,00; en S2, +58,33 y −31,48. Ese cambio de magnitud explica por qué S2 ganó aun acertando menos de la mitad. Compras: 6/14 signos de precio correctos, −28,51 USD netos. Ventas: 19/44, +138,93.

**Conciliación anual en USD.** +174,48 al mid, menos 17,63 por spread y 0,03 por conversión, dejan +156,82 antes de comisión. La comisión simulada de 0,80 pb por operación resta 46,40 USD: quedan **+110,42**. Los costes absorbieron el 36,7 % del bruto. Con 4 pb el neto es −75,18 USD. La comisión media de equilibrio en este libro fue 2,70 pb por operación, después del spread, sin deslizamiento extra. En enero–junio el bruto ya era negativo: ningún recorte de comisión hasta cero lo rescata.

**¿Se eligió bien el lado, dados los mismos instantes?** En las mismas 58 entradas, 4.096 permutaciones asignaron los mismos números de compras y ventas por semestre y día semanal. Mediana: 29 aciertos y +51,85 USD; p95: 33 y +478,94 USD. 3.641/4.096 igualaron o superaron los 25 aciertos observados y 1.758/4.096 igualaron o superaron el neto. Es una referencia condicional sobre un solo año, no una estimación de rentabilidad futura.

**Contrafactual estacional.** Si se sustituye solo el lado por el signo estacional futuro observado en las mismas 58 aperturas, el neto a 0,80 pb es +936,16 USD (+168,43 y +767,72 por semestre), con 36/58 signos de precio correctos. No es un techo de beneficio ni una señal disponible en producción. Muestra que en esta muestra había información útil en la etiqueta, pero predecir parte de ella no conservó una ventaja demostrable sobre el control. No invertir la señal, no optimizar la comisión ni promover esta apertura.

[Detalle por origen](attribution.csv) · [por semestre y lado](summary.csv) · [control de permutación](control.json). Ejecutar en CPU `python -m tools.role538_direction_bridge` y `python -m pytest -q tests/test_role538_direction_bridge.py`; el script verifica hashes de origen y reconcilia ambos escenarios con 537.
