# 567. Historia real adicional disponible: USDJPY H6, 66 entradas

Se recuperaron **2.101 ventanas reales adicionales (+37,52 %)** sin cambiar
el conjunto de variables, el paso de dos horas ni la definición del margen.
El primer origen admisible del prefijo es 2016-07-14 21:00 UTC y el último
2017-12-29 03:00 UTC. Las 5.600 filas de TRAIN 2018-21 quedan intactas; el
ajuste ampliado dispondría de 7.701. La fecha de una fila es el origen de
decisión, no el minuto de ejecución.

| Período | Reloj de negocio | Entrada válida y etiqueta estacional | Con ambas etiquetas ejecutables | Selección sin solapamiento |
|---|---:|---:|---:|---:|
| 2014-15 | fuera del paquete | — | — | — |
| 2016 | 2.355 | 686 | 676 | 121 |
| 2017 | 2.349 | 1.474 | 1.425 | 260 |
| 2018-21 (original) | 9.270 | 5.787 | 5.600 | 1.021 |

Las 2.101 oportunidades no son 2.101 trades independientes. El prefijo abarca
77 semanas activas y contiene un subconjunto cronológico de 381 posiciones
sin solapamiento. De las 2.160 ventanas del prefijo con entradas y objetivo
estacional, 59 no tenían el fill exacto de entrada; no se imputaron ni se
contabilizaron como NOP. No se obtienen ocho años completos de este paquete:
la conversión del reloj verificada en 508 comienza en 2016, y el escalador
expansivo exige historia previa. Esto no descarta otros proveedores para
construir y verificar un tramo anterior.

**Reconciliación.** Sobre 2018-21 se reprodujeron exactamente índices, horas
de entrada y salida, cuatro cotizaciones bid/ask, ambos márgenes y los
4.804.800 valores de entrada de 548. El objetivo estacional de 539 se
reconcilió a su precisión nativa float32. Se conservaron la máscara de negocio
y las reglas de 539 (fill al minuto siguiente, salida H6 admisible, comisión
del escenario ya incluida). No se ejecutó entrenamiento ni se midió
rendimiento en monitor, test o demo.

**Uso.** [El prefijo](real_prefix.csv.gz) contiene índices y etiquetas, no
una copia duplicada de los tensores. Para cada fila, tomar
`windows[ix][:, ids]` del NPZ 508, donde `ids` son los índices en `names`
de las 66 columnas ordenadas en [el recibo](receipt.json). Comprobar el hash
del tensor completo del prefijo. El siguiente contraste es comparar el
ajuste con y sin estas 2.101 filas, manteniendo fijos receta, validación,
inicialización y regla de parada. Mide el efecto de **añadir este período**
(cantidad y regímenes distintos), no el efecto aislado del número de ejemplos.

[Protocolo](PROTOCOL.md) · [Cobertura por año y por requisito](coverage.csv).
Reproducir en el entorno de 539 con la caché de cotizaciones de 511:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m tools.role567_real_prefix /var/tmp/role548-paired-f32.npz
```
