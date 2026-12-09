# 623. Epoca H4 completa en tres GPU

**Alcance:** coste real del cuarteto y reproducibilidad tras reanudar. No es una
calificacion B0 ni una prueba de estabilidad entre semillas. Los cuatro expertos
de clasificacion parten de inicializaciones nuevas; no es SAC ni un ajuste de
cabezas sobre representaciones congeladas.

| Requisito | Comprobacion | Resultado |
|---|---|---|
| FIT completo 2020-2023 | Hashes de las ventanas y 16 archivos de etiquetas; censo CPU independiente, contador por fila en el lote realmente usado | 1.305.679 contrafactuales, 2.551 lotes de hasta 512, cada fila una vez. No son trades independientes. |
| Cobertura por rol | OPEN_BUY, OPEN_SELL, CLOSE_BUY, CLOSE_SELL | 76.196, 76.196, 569.834 y 583.453 filas; ultimos lotes 420, 420, 490, 285. |
| Entrenamiento integral | AdamW 0,0003, weight decay 0,001, BCE. Delta L2 relativo entre ancla y final, cinco pasos | En cada rol cambiaron las 22 ramas, fusion, atencion, nucleo y cabeza. Rango global por grupo 0,095%-1,255%. No mide generalizacion. |
| Inferencia y replay | 24.026 ventanas FIT + 6.162 de monitor por rol; motor nativo, costes, cuenta de 10.000 USD por split | FIT: 1.260 entradas, -3.058,35 USD, DD 31,11%. Monitor 2024 hasta 30 dic exclusivo: 50 entradas, -96,57 USD, DD 2,44%. |
| Reinicio con cursor, RNG y Adam | Nuevo proceso por rol repite los ultimos cinco lotes; hashes y cuenta tick a tick | Sin diferencias al reanudar en la misma GPU. Ambos libros tambien coinciden exactamente con CPU 622. |
| Coste observado | Tiempo desde despacho hasta primer par de libros; hasta segundo par | 34,15 s y 50,06 s. Datos ya distribuidos: incluye comprobacion, lecturas, staging, inicializacion GPU, FIT, inferencia, recuperacion de salidas y replay; **no** incluye distribuir de cero el archivo historico. |

Evidencia: [censo](AUDIT.json), [epoca](REFERENCE.json), [reinicio](RESUME.json);
los cuatro archivos `*-WEIGHTS.json` dan los movimientos por grupo.
Usar `DUAL_HOST=<dos-gpu> CPU_HOST=<auditor-cpu> bash tools/run_role623_real_cuda.sh <replica-622>`.
Las dos GPU de cierres trabajan simultaneamente, la tercera serializa las aperturas,
y otra CPU audita sin ocupar su GPU. La secuencia no reduce datos ni lanza B0.
La barrera de 618 sigue en pie: cerrar admision temporal de D1 y probar como
conjunto el entrenador multiepoca, su scheduler y registro/observador de meseta
antes de calificar las tres semillas. No extrapolar una epoca a convergencia.

**Repeticion integral:** otro despacho desde cero y con los mismos datos,
semillas, dispositivos y receta tardo 33,52 s hasta el primer par de libros y
51,19 s incluyendo la reanudacion. El [comparador](../../../tools/role623_compare.py)
verifico las cuatro proyecciones, los cambios relativos de pesos por grupo y
todos los libros contra la referencia nativa CPU: [recibo](REPEAT.json).
Ni repetir la semilla ni reanudar Adam cuenta como una nueva semilla cientifica.

**Inspeccion D1 en paralelo:** los cuatro parquet derivados de cotizaciones que
usa el reloj 621 solo tienen timestamp de barra, OHLC, m30_exact y source. Los
recibos de linaje M30 cuentan 31.198 horas verificadas en AUDUSD y GBPUSD,
31.184 en USDCHF y 31.200 en USDJPY, con cero discrepancias OHLC. Esto verifica
construccion de barras, no hora historica de recepcion. Para afirmar disponibilidad
al origen hace falta enlazar con evidencia de recepcion o declarar expresamente
una prueba retrospectiva de barras cerradas bajo un supuesto de latencia.
