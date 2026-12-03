# 539. El objetivo económico redujo la exposición; no acreditó mejores aperturas

[Protocolo anterior al ajuste](PROTOCOL.md), commit `2c84ed19`. USDJPY H6, cinco parejas. Dentro de cada pareja se congeló el mismo encoder completo de 532 usado en 537 (semillas 7, 31, 71, 123, 251), con las mismas 13 observaciones, stride 2, 66 columnas y 208 activaciones. Ambas cabezas se ajustaron de nuevo; no se compara un refit nuevo con los resultados de otra política de 2022. La salida estacional es un escalar con dos signos; la económica estima dos márgenes, BUY y SELL contra NOP. Ambas usan dos salidas lineales, idéntico arranque, orden de lotes y regla de adjudicación. El objetivo económico ya incorpora los costes: el umbral de acción es cero, sin descontarlos dos veces.

| Cuenta sobre 10.000 USD, nominal fijo de 10.000 USD | Estacional | Económica |
|---|---:|---:|
| Neto ene–jun 2023 (14 slots) | −95,57 USD; 7 órdenes | 0,00 USD; 0 órdenes |
| Neto jul–dic 2023 (44 slots) | −104,01 USD; 25 órdenes | +45,18 USD; 3 órdenes |
| Neto total, FXCM bid/ask y escenario 0,80 pb ida/vuelta | −199,59 USD | +45,18 USD |
| Ganadas / compras; ganadas / ventas | 1/3; 11/29 | 0 compras; 2/3 ventas |
| NOP / slots disponibles | 26/58 | 55/58 |
| DD realizado máximo (no intrabar) | 2,47 % | 0,15 % |
| Sensibilidad 4 pb, sin cambiar órdenes | −301,99 USD | +35,58 USD |
| Reloj emparejado: mediana / p95 | +28,32 / +311,13 USD | +12,82 / +95,63 USD |

**Decisión: no pasa.** Delta económico menos estacional +244,77 USD, IC descriptivo semanal pareado [−212,94; +720,50]. No operar da 0 USD. La rama económica no ganó nada en el primer semestre ni superó el p95 de su reloj: 1.160/4.096 controles la igualaron o superaron. Esta comisión es un escenario, no una tarifa observada del broker; sin deslizamiento adicional. No se promueve a demo, no se declara rentabilidad ni se ajusta el umbral en este período.

**Por qué difieren.** En 30 órdenes de la estacional la económica se abstuvo, evitando 195,03 USD netos de pérdidas agregadas. Las dos operaciones comunes sumaron −4,56 USD para ambas, y una venta exclusiva añadió +49,74 USD. En los 55 NOP económicos solo **uno** fue NOP unánime: en 54 hubo desacuerdo entre semillas. Individualmente propusieron entre 1 y 16 compras y entre 24 y 29 ventas; ninguna compra llegó a consenso. La diferencia observada no prueba que la cabeza económica sepa elegir el lado. Próximo diagnóstico de bajo coste: cuantificar con las predicciones ya guardadas la estabilidad de BUY/SELL/NOP por pareja de semillas y su distancia al umbral en **validación** antes de diseñar otra regla; no rescatarla eligiendo una mayoría en 2023.

**Entrenamiento.** 5.600 ventanas emparejadas: 1.425 (2018), 1.376 (2019), 1.379 (2020), 1.420 (2021). Monitor 2022: 1.404. Una ventana da dos contrafactuales, no dos trades independientes. Los dos brazos ven los mismos precios, orígenes y embeddings, con escalas de target estimadas en TRAIN por salida. AdamW L1, lote 256, LR 3e−4, decay 0,004, máximo 2.000 épocas, espera de parada 80 desde época 100, ReduceLR 20 desde época 20, restauración de pesos y momentos, división por 5. Las diez corridas terminaron con espera 80 y cuatro reducciones. Campeones por semilla: estacional 1/2/3/26/40; económica 40/107/41/82/40. Última época 179 en nueve, 187 en económica/31. Que un campeón aparezca pronto no prueba convergencia. Los MAE normalizados de dos targets distintos no sustituyen la comparación de cuentas.

**Cobertura y corrección de ejecución.** El calendario corto de 537 empezaba a finales de 2019. Se descartó una primera ejecución con solo 2.799 ventanas de TRAIN y sin resultado económico. Antes de puntuar 2023 se repitió el ajuste con el prefijo histórico de [397](../397_HISTORICAL_61_PREFIX.md); de 320 intervalos comunes, 319 son idénticos y en el restante el prefijo empieza la exclusión de fin de 2019 un día antes. Es una exclusión de investigación, no una clausura oficial. Se añadió una comprobación que exige los cuatro años de ajuste y 2022. Un CSV semanal sin filas se omite, no se inventan precios. Para el período posterior hubo 156 horarios previstos y 58 admisibles; todos estos tuvieron fill ejecutable. **No hubo señales disponibles de marzo a julio.** En los 44 miércoles/jueves presentes en el NPZ pero no admisibles se verificó la discontinuidad de los timestamps de la ventana; no se rellenaron datos ni se imputó NOP. El resultado describe los slots observables, no cobertura continua de todo el año.

**Auditoría y reproducción.** [Pesos por semilla, épocas y hashes de embeddings](runs.csv), [curvas](curves.png), [etiquetas emparejadas](labelled.csv.gz), [horarios](schedule.csv), [señales anteriores a leer cotizaciones 2023](signals.csv), [libro](book.csv) y [veredicto](result.json). Se recargaron los diez archivos de pesos para reproducir las dos predicciones y los votos por fecha; se verificaron etiquetas bid/ask y P&L con otra implementación. Sin reentrenar el encoder, usar 2024 ni ejecutar órdenes reales.

`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.role539_target_pair`; verificación: `python -m pytest -q tests/test_role539_target_pair.py`.
