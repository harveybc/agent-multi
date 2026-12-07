# 602. El momento de apertura frente a la politica posterior

En este panel historico, **la diferencia entre los grupos de oportunidades
domina la diferencia entre continuaciones**. No significa que el actor 7
sea un mejor selector: los grupos son desacuerdos NOP/direccion de 601, no
listas de operaciones que los actores nativos necesariamente quisieran abrir.

USD medios de saldo terminal al abrir menos esperar, despues de costes, por
caso ejecutable. Todas las intervenciones comienzan con la cuenta plana en
10.000 USD; son independientes y no se suman como retorno de cartera.

| Origen de la oportunidad | Intentos | Ejecutables | Continuacion 7 | Continuacion 19 |
|---|---:|---:|---:|---:|
| Grupo 7 | 148 | 102 | +6,82 | +9,22 |
| Grupo 19 | 216 | 168 | -4,33 | -4,12 |
| Union sin duplicados | 362 | 269 | -0,12 | +0,92 |

La interseccion comprende dos intentos, uno ejecutable. En este ultimo la
orden gano 25,34 USD directos pero su ventaja terminal fue cero bajo ambas
continuaciones. En la union, el efecto directo medio fue +0,89 USD en ambas;
el posterior fue -1,01 USD con 7 y +0,03 con 19. Los 93 rechazos estan fuera
de esas medias; en ninguno cambiaron el saldo al sustituir esperar por abrir.

Con continuacion 7, cambiar del grupo 19 al 7 suma **11,14 USD** por caso;
con continuacion 19 suma **13,34 USD**. La diferencia propia (7/7 menos
19/19) es +10,94. Promediando los dos ordenes de sustitucion se descompone
en +12,24 por composicion y -1,31 por continuacion, con conciliacion antes
de redondear. No es una estimacion causal de habilidad entre semillas.

| Ano | Origen 7: continua 7 / 19 | Origen 19: continua 7 / 19 | Union: 19 menos 7 |
|---|---:|---:|---:|
| 2020 | +10,87 / +13,44 | -2,19 / +4,26 | +4,85 |
| 2021 | +5,85 / +14,21 | -2,48 / -7,39 | -1,18 |
| 2022 | +1,84 / +5,79 | -13,57 / -14,98 | +1,02 |
| 2023 | +13,77 / +7,48 | +3,79 / +5,97 | -0,51 |

El grupo 7 supera al 19 en cada ano bajo ambas continuaciones. La mejor
continuacion sobre la union cambia segun el ano. Son datos TRAIN de los
actores, cuyos campeones se eligieron en 2024: no hay confirmacion
prospectiva ni razon para promover la combinacion 7/19.

Siguiente contraste: comparar el grupo 7 con ticks de control ejecutables
del mismo periodo, lado y horario y con volatilidad previa comparable.
Usar solo covariables disponibles al decidir, mantener los dos continuadores
y reportar cobertura del emparejamiento; no escoger controles por ganancias
futuras ni ajustar una nueva regla en este panel.

[Protocolo](PROTOCOL.md) · [Resultados, incluidos exclusivos e interseccion](RESULT.json)
· Casos: [2020](cases-2020.csv), [2021](cases-2021.csv), [2022](cases-2022.csv),
[2023](cases-2023.csv).

Reproduccion con el interprete de 599 y los paquetes autenticados de 600:

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dest="$HOME/.local/state/agent-multi/cross602"
printf '%s\n' 2020 2021 2022 2023 | xargs -P4 -I@ python tools/role602_crossed_open.py @ "$dest"
```
