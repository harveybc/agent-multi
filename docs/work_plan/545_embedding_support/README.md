# 545. El exceso de MAE de la cabeza económica se concentra fuera de rango

[Protocolo previo](PROTOCOL.md), commit `826cd2d2`. USDJPY H6: encoder 7,
66 entradas, ventanas de 13, 5.600 orígenes de TRAIN 2018–21 y los mismos 1.404
de 2022 de 544. No se ajustaron pesos, escalas, umbrales con etiquetas ni
política. No se usaron 2023 ni métricas de cuenta. Todos los MAE están en
unidades de desviación TRAIN por lado, con BUY y SELL a igual peso.

| Ventanas 2022 | n | MAE lineal | MAE mediana TRAIN | Exceso por ventana | Exceso BUY / SELL | Fracción del exceso neto |
|---|---:|---:|---:|---:|---:|---:|
| Alguna coordenada fuera de rango | 1.063 | 2,6692 | 1,5349 | +1,1343 | +1,1776 / +1,0910 | 97,94 % |
| Ninguna fuera de rango | 341 | 0,9570 | 0,8826 | +0,0744 | +0,0765 / +0,0724 | 2,06 % |
| Cuarto más distante (segundo contraste) | 351 | 3,6712 | 1,6896 | +1,9815 | +2,0627 / +1,9004 | 56,50 % |
| Otras ventanas del segundo contraste | 1.053 | 1,7807 | 1,2721 | +0,5086 | +0,5259 / +0,4913 | 43,50 % |

**Lectura.** Fuera significa cruzar en al menos una de las 208 coordenadas
principales el mínimo o máximo de TRAIN. La diferencia en exceso por ventana
fuera menos dentro fue +1,0598 (IC descriptivo semanal 95 % [+0,7395; +1,3885];
45 semanas representadas fuera, 24 dentro, 52 en total). En el cuarto superior
de distancia RMS blanqueada fue +1,4729 sobre el resto [+0,9491; +1,9922].
1.113 ventanas superaron el p95 de distancia TRAIN (1,8552); el p75 del monitor
fue 8,3716, sólo descriptivo. Incluso antes de rotar las activaciones, 1.000
ventanas cruzaron algún extremo por canal. En la base rotada las 208 direcciones
cruzaron sus límites al menos una vez; esto no significa que todas lo hicieran
en cada ventana ni que todas pesaran igual en las salidas.

**Intervención sin reentrenamiento.** Recortar sólo las coordenadas excedidas al
extremo TRAIN y conservar intercepto y pesos bajó el MAE de 2,2533 a 1,9920
(delta −0,2613, IC semanal [−0,3937; −0,1473]). Aun así, la mediana constante
obtuvo 1,3765. El recorte reduce parte del error, no basta para recomendar
la cabeza. La asociación por ventanas no distingue entre cambio de distribución
de las entradas, propagación por el encoder y cambio en los márgenes económicos.
Un punto dentro de todos los rangos tampoco garantiza que su combinación se
haya observado en TRAIN.

**Decisión.** No adoptar el recorte ni reentrenar por este resultado. Siguiente
contraste: rastrear con el mismo encoder congelado dónde aparece primero el
desplazamiento (entradas por familia, extractores, fusión o núcleo), comparando
por módulo con su propia referencia TRAIN y con un control temporal interno.
Mantener las etiquetas fuera de la definición de distancia. No usar estos
resultados para quitar entradas ni para promover una estrategia de trading.

[Resultados, intervalos y recuentos](result.json) · [por ventana](windows.csv.gz)
· [por dirección y salida](axes.csv). Las dos últimas columnas de la tabla por
dirección expresan desplazamientos absolutos en unidades normalizadas: pueden
cancelarse entre ejes y no son contribuciones aditivas al MAE.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m tools.role545_embedding_support
python -m pytest -q tests/test_role544_deterministic_lad.py tests/test_role545_embedding_support.py
```
