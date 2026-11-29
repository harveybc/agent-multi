# 504. Veto de cartera antes de abrir, sin invertir la señal

**Alcance: comparador offline de investigación, no gobernante.** No entrena, no recalibra, no modifica la ejecución del broker. Hipótesis: la coordinación puede mejorar el resultado frente al mismo conjunto de propuestas con menor exposición. La unidad de asignación es margen y no pérdida al SL.

Contrato previo a resultados: 10.000 USD iniciales, margen total máximo para nuevas aperturas 10 % del saldo; cuatro pesos no negativos que suman a lo sumo uno (referencia equiponderada: 25 %); tamaño local q entre 0 y 1. Margen = saldo realizado × 0,10 × peso × q, limitado además por margen disponible y equity. Una posición por activo, sin aumentos ni reversiones. Máximo cuatro. En una hora con cierre no se reabre el mismo activo. Los límites no liquidan posiciones existentes. Esta versión supone márgenes continuos y costes proporcionales al tamaño; si hay lotes mínimos, costes fijos, stops dependientes del tamaño o impacto, se requiere replay nativo.

A: pesos sólo para tamaño. B: mismos pesos y propuestas; veto si el subconjunto propuesto excede el tope de exposición USD neta, sin voltear las direcciones. Referencia explícita no ajustada: límite de 2,5 veces equity en notional USD (equivalente a 5 % de margen a 1:50). BUY USDCHF/USDJPY y SELL EURUSD/NZDUSD cargan USD positivo; sus opuestos negativo. Esto limita el factor USD, no estima covarianza, pérdida al SL ni riesgo total. Se usa notional USD a la entrada para cada posición. El árbitro evalúa conjuntamente todos los subconjuntos admisibles y maximiza ventaja neta prevista en USD. Las posiciones existentes siguen su curso. La variante A también respeta margen global. Si hay empate BUY/SELL o no hay ventaja positiva no abrir. C: volver a ejecutar A escalando su tamaño para aproximar retrospectivamente la exposición media de B; informar el error, no tratar C como política desplegable.

| Requisito | Prueba antes de cualquier comparación económica |
|---|---|
| Una cuenta, tamaño y exclusión | 4 pares propuestos simultáneamente, q=1; no duplicar rel_volume ni abrir dos veces el mismo par |
| Orden de las propuestas irrelevante | Permutar filas; misma selección, preservar combinaciones que se cubren |
| Sin anticipación | El selector no recibe marcas ni cierres futuros; rechazar publicación posterior al origen y verificar que una alteración futura no cambia la primera selección |
| Contabilidad | NAV con marcas de salida netas; al liquidar todo coincide con saldo; rechazar marcas ausentes |
| Control de exposición | Contrastar B con A y C sobre mismo reloj; informar el desajuste y las órdenes vetadas, no atribuir rendimiento a una bajada de exposición |

## Estado y datos para el replay

Los cuatro pares constan en el [checkpoint de predictor](https://github.com/harveybc/predictor/blob/3a2bbf4e/docs/handoffs/RETSU_PHASE1_MASTER_CHECKPOINT_2026_11_22.md). Se verificaron en lectura los checkpoints H6 de EURUSD (SHA-256 comienza por edc2749b), USDCHF (74941d6b), USDJPY (3b43c55c) y NZDUSD (fb0869be). Son predictores del incremento estacional en unidades de precio, no del valor económico neto de abrir. La prueba 503 sólo contiene especialistas económicos EURUSD y sus decisiones de muestra no forman una cinta completa de cuatro activos. No se reinterpretan las salidas de Retsu como órdenes.

Se comprobó el histórico H1 de los cuatro pares en el lago: 6.199 marcas horarias comunes en 2024. En 51 martes con par consecutivo 14:00–15:00 UTC, se inyectaron **propuestas de prueba** simultáneas que cargaban todas el mismo signo de USD. A admitió 204 y B 102, conforme al límite; prueba de reloj y asignación, no de ventaja del predictor. Sólo se usaron aperturas históricas en ese chequeo, sin suplir huecos. Las barras OHLC consultadas no tienen bid/ask separado. [Recibo](market_check.json).

El **replay económico de los cuatro especialistas no se calificó**. Insumo que falta en los artefactos verificados: exportación del responsable de la estrategia con propuestas causales y liquidaciones simuladas netas de los mismos cuatro controladores. Si aún no se generó ese producto, primero se necesita congelar el adaptador de predicción a acción y reglas por activo; añadir el signo de la predicción como sustituto cambiaría el experimento. El proveedor debe adjuntar versión de señales/estrategia, fechas de ajuste, sellos de publicación, fuente de cotizaciones, calendario y costes (spread, comisiones, slippage y financiación, con conversión a USD). Para probar presupuestos dinámicos también se necesita su serie publicada en cada origen. Como primera referencia, la equiponderación fija no requiere inferir pesos futuros.

Interfaz de los dos CSV y comprobaciones para la entrega:

- **proposals.csv**: una fila por activo y snapshot del reloj común, incluyendo los instantes que sólo requieren marcar posiciones. Columnas: `t,known,asset,weight,q,buy,sell,leverage`. Tiempos en segundos Unix UTC; `known` es la última disponibilidad entre entradas, señales y peso. BUY/SELL son estimaciones económicas **netas en USD por USD de margen solicitado**, sobre una base común. NOP = 0. El gestor no da vuelta la dirección. El productor aplica la máscara de negocio y documenta NOP explícito; una señal faltante no se transforma en cero. q y peso adimensionales. El tamaño marginal óptimo y los pesos dinámicos quedan fuera de este ensayo.
- **marks.csv**: `origin,asset,side,t,net,final`. Para cada propuesta operable, un camino por dirección relevante desde la entrada hasta la salida de la estrategia, para poder evaluar incluso la orden vetada. `side` = +1 compra o −1 venta. `net` = PnL acumulado de liquidación **neto** en USD por USD de margen inicial, incluido el coste de entrada en la primera marca. `final` = 1 sólo en la liquidación. Un único reloj común permite marcar abiertas, incluyendo durante la inactividad de otro activo. El productor debe entregar fills, marcas y conversiones justificadas; nada de relleno implícito.
- Resultados: curvas A/B/C de balance, equity y margen; retorno y máximo drawdown a la resolución del reloj; exposición media ponderada por tiempo. Comparar B con C sólo si `exposure_matched` es verdadero. El control C iguala una media, no la distribución temporal ni el riesgo por moneda. Cada propuesta factible de tamaño positivo queda vinculada a su resultado aislado, incluso si se vetó; no sumar vetos hipotéticos al rendimiento del libro. Una misma señal puede no aparecer en otra rama por seguir ocupada su posición.

```bash
PYTHONPATH=. python -m pytest -q tests/test_role504_portfolio.py
python -m tools.role504_market_check "$FX_G10_ROOT" /tmp/504-clock.json
python -m tools.role504_portfolio proposals.csv marks.csv /tmp/504-economic
```
