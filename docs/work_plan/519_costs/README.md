# 519. ¿En qué punto pierden las ventas mejor puntuadas?

En USDJPY H6, el encoder y la lectura de la última observación pierden en bruto. En cambio, el movimiento medio favorece a las ventas superiores de ventana completa y PCA208. Ambas siguen ligeramente positivas tras spread y conversión, y se vuelven negativas con la comisión simulada. Este diagnóstico no cambia el modelo ni demuestra una ventaja bruta estable.

| Lectura de 518, mejor venta de la celda | Bruto mid/mid | Spread + conversión | Antes de comisión | Comisión ida y vuelta | Neto | Ganan en bruto / neto |
|---|---:|---:|---:|---:|---:|---:|
| Encoder congelado | −1,82 | 0,35 | −2,18 | 4,00 | −6,18 | 45,5 % / 35,9 % |
| Última observación | −0,38 | 0,37 | −0,76 | 4,00 | −4,76 | 48,5 % / 38,7 % |
| Ventana completa | +1,30 | 0,38 | +0,92 | 4,00 | −3,08 | 50,3 % / 41,4 % |
| PCA208 | +1,59 | 0,37 | +1,22 | 4,00 | −2,78 | 50,6 % / 41,6 % |

Valores medios en puntos básicos por venta hipotética sobre nominal; redondeo después de agregar. El cruce de cero para la comisión total sería **0,92 pb** en ventana directa y **1,22 pb** en PCA, manteniendo el spread observado y sin otros cargos. No son tarifas recomendadas ni cotizaciones contractuales. La liquidación JPY→USD representa menos de 0,001 pb de coste medio en los cuatro grupos superiores.

Los intervalos descriptivos al 95 % del bruto son [−1,45; +4,08] en ventana directa y [−1,05; +4,20] en PCA. Ambas tuvieron bruto positivo en cuatro de los siete semestres y neto positivo en tres. La mejora **relativa** de ranking de 518 no equivale a siete semestres rentables. No reducir la comisión en la prueba para hacer positivo el resultado; contrastar por separado contra el contrato real de ejecución si hay evidencia de tarifas distintas.

**Reconciliación.** Se verificaron los hashes de las cotizaciones indicativas FXCM M1. Reutilizamos todos los orígenes elegibles y los scores guardados de 518, sin reentrenar ni recalibrar. Entrada en t+1 minuto, salida en la primera cotización válida desde t+6 horas (54 de 4.834 orígenes tuvieron retrasos de 1 a 5 minutos). Para SELL: bruto por movimiento de mid a mid; ejecutar venta al bid y compra al ask y convertir al mid de salida permite identificar el coste del spread; la conversión ejecutable según el signo del P&L añade el coste de liquidación. Al final se restan los 2 pb de comisión simulada por lado. Todos los netos por origen y los extremos superiores e inferiores de cada brazo y semestre coinciden con 518 (tolerancia absoluta 1e−9 pb).

Cada celda del mismo semestre, día y hora UTC y grupo de hasta cuatro semanas pesa igual; empates en el extremo se promedian. Se excluyen celdas sin dos scores distintos, como en 518. Quedan 1.302 celdas y 44 grupos con celdas comparables. Intervalos: remuestreo de esos grupos dentro de cada semestre, 10.000 réplicas, semilla 519. Los extremos se conocen retrospectivamente y las posiciones hipotéticas pueden solaparse; no es un libro desplegable. No se utilizó 2024 ni se modificó producción.

[Resumen de ambos extremos](summary.csv), [siete semestres](by_head.csv), [atribución por celda](cells.csv.gz), [reconciliación por origen](reconciliation.csv.gz). Reproducción: `python -m tools.role519_costs docs/work_plan CACHE511 docs/work_plan/519_costs`.
