# 520. USDJPY H6: sensibilidad al contrato de ejecución

30 de noviembre de 2026. ¿La conclusión de [519](../519_costs/README.md) depende de los 4 pb de comisión simulada? Sí para el signo de dos medias; no para la decisión de no promover el candidato. No se reentrenó, no se consultó 2024 y no se abrió ninguna orden.

| Mejor venta por celda, pb por nominal | 519: spread FXCM + 4 pb | FXCM sin comisión | FXCM + 0,80 pb | Spread-only mínimo publicado | Core mínimo publicado + 0,80 pb |
|---|---:|---:|---:|---:|---:|
| Encoder congelado | −6,18 | −2,18 | −2,98 | −2,77 | −2,71 |
| Última observación | −4,76 | −0,76 | −1,56 | −1,33 | −1,27 |
| Ventana completa | −3,08 | +0,92 | +0,12 | +0,35 | +0,41 |
| PCA208 | −2,78 | +1,22 | +0,42 | +0,64 | +0,71 |

La comisión pública Core de OANDA Global Markets es 40 USD por millón USD por lado, ambos cobrados al abrir: 8 USD por 100.000 USD nominales, es decir 0,80 pb por operación completa. En Spread-only la comisión explícita está incluida en el spread. OANDA publica USDJPY **desde** 1,1 y 0,1 pips, respectivamente. No son medias horarias, ni tarifas históricas verificadas, ni evidencia de qué modalidad tiene nuestra demo. [Condiciones Core y Fee Group](https://help.oanda.com/bvi/en/faqs/spreads-commission.htm); [tabla oficial de spreads](https://www.oanda.com/bvi-en/cfds/our-pricing/).

Las primeras tres columnas usan las cotizaciones indicativas FXCM M1 a entrada y salida. En las dos últimas conservamos sus mids y sustituimos el spread entero en ambos instantes, **sin sumar** el antiguo: bid/ask = mid ± pips × 0,01 / 2. Se vende al bid y se recompra al ask; se convierte el P&L a USD al lado ejecutable correspondiente. Sin slippage adicional ni financiación. Ejemplo: con spread FXCM y tarifa Core, PCA208 tolera apenas otros 0,42 pb de coste medio antes de perder el margen; ventana completa, 0,12 pb. El punto básico es sobre nominal, no sobre balance.

**Incertidumbre.** Para PCA208 con spread FXCM y comisión Core, IC descriptivo del 95 % [−2,22; +3,03] pb; para ventana completa [−2,64; +2,90]. Incluso en el escenario optimista de spread Core mínimo, PCA208 queda en [−1,94; +3,31]. Son los mismos 4.834 orígenes, 1.302 celdas, 44 bloques de remuestreo y extremos retrospectivos de 519. No representan 1.302 ejecuciones realizables. La decisión en tiempo real no puede escoger el mejor score entre semanas futuras. Un coste menor no corrige esa limitación.

**Cuenta demo.** VM de MT5 encendida; revisión del puente en modo de solo lectura. USDJPY: 0 de 437 eventos de trading, 0 de 470.176 observaciones de símbolo, 0 de 3.356.700 barras y 0 de 30.960 observaciones de posición. Sin Fee Group confirmado. Ausencia en el puente no equivale a ausencia de operaciones en el historial completo del terminal. No se dedujo una tarifa de cero de estos recuentos.

**Decisión:** mantener los resultados como sensibilidad, no como beneficio de cuenta. [Entrega para Retsu](RETSU_VERIFICACION_USDJPY.md). Si se acredita un margen con costes representativos, el siguiente contraste es un replay cronológico con regla fijada de antemano, una posición, financiación y fills comparables; no otra optimización de los extremos.

[CSV completo: ambos extremos y cuatro brazos](summary.csv). Reproducir con `python -m tools.role520_fee_scenarios docs/work_plan CACHE511 docs/work_plan/520_broker_cost`; se comprueban hashes de cotizaciones, netos individuales y todas las métricas agregadas del control contra 519 con tolerancia 1e−9 pb.
