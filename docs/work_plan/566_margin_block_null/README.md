# 566. ¿La mejora en ajuste exige alinear los márgenes con su ventana?

**No superó el criterio previo.** Se reprodujeron los seis MAE de ajuste de
565 y se hicieron 588 refits de control (594 ajustes LAD en total). Cada uno
usó el mismo diseño, mediana y escala que su referencia. BUY y SELL se movieron
juntos; no se mezclaron años ni se puntuaron desenlaces posteriores.

Ganancia = reducción del MAE frente a la mediana, en desviaciones de TRAIN
del objetivo. Mayor es mejor. Primero se promedian los dos lados; para el
resultado conjunto se da el mismo peso a cada uno de los tres ajustes anidados.

| Prefijo de ajuste | Filas | Ganancia real | P95 rotación | Réplicas >= real | P95 mismo horario | Réplicas >= real |
|---|---:|---:|---:|---:|---:|---:|
| 2018 | 1.425 | 0,02016 | 0,02697 | 10/49 | 0,03019 | 12/49 |
| 2018-19 | 2.801 | 0,01052 | 0,01114 | 6/49 | 0,01588 | 19/49 |
| 2018-20 | 4.180 | 0,00817 | 0,00830 | 3/49 | 0,00655 | 0/49 |
| Conjunto | — | **0,01295** | **0,01462** | **7/49** | **0,01697** | **9/49** |

Las medianas de control conjuntas fueron 0,00942 y 0,01004. Las fracciones
de cola incluyendo el observado fueron 0,16 y 0,20: son referencias
descriptivas, no pruebas exactas bajo estacionariedad. La rotación movió todas
las filas. El control de horario movió 960/1.425, 1.853/2.801 y 2.642/4.180;
las semanas de patrón único se quedaron donde estaban. En el último prefijo
el resultado real superó a las 49 réplicas de horario, no al P95 de rotación.
No se escogió el control ni el prefijo más favorable después de ver los datos.

**Decisión.** El procedimiento consigue una reducción apreciable del error aun
con etiquetas desplazadas. No se demuestra que toda la señal sea ruido, pero
esta mejora dentro de TRAIN no justifica afinar esta cabeza. Además, en
[565](../565_train_margin_transfer/README.md) perdió contra la mediana al año
siguiente en los seis pares año/lado. Cerrar este diagnóstico sin repetir
dimensiones, semillas o umbrales. No cambia la referencia de pronóstico
estacional, ni autoriza una cuenta, DEAP o demo.

[Protocolo previo](PROTOCOL.md) · [Resumen por corte y control](summary.csv) ·
[594 errores, cobertura y certificados de optimización](fits.csv.gz).
Las claves de corte en los CSV son los años posteriores de 565 (2019-21),
no el último año utilizado para ajustar.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m tools.role566_margin_block_null /var/tmp/role548-paired-f32.npz
```
