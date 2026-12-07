# 603. ¿Importó el momento de abrir?

Sí, en el subconjunto comparable de TRAIN. Para cada caso y su control se impuso la misma dirección, empezando sin posición y con 10.000 USD. El valor de abrir es la diferencia de saldo al cierre del año entre abrir ahora y esperar este tick, dejando que la misma política decida después. La ventaja emparejada es ese valor en el caso menos ese valor en el control. Son simulaciones alternativas, no una secuencia de operaciones acumulables.

| Continuación congelada | Abrir vs esperar: caso | Abrir vs esperar: control | Diferencia neta | Orden directa | Efecto posterior | Pares favorables |
|---|---:|---:|---:|---:|---:|---:|
| 7 | +10,29 | -8,66 | +18,95 | +22,04 | -3,09 | 51/85 |
| 19 | +12,67 | -9,92 | +22,60 | +22,56 | +0,04 | 55/85 |

USD medios por intervención, después de costes. El diferencial de costes caso menos control fue +0,26 y +0,53 USD. La ventaja procede principalmente de la orden inicial, no de liberar la cuenta para otra operación posterior.

| Año | Pares | Diferencia neta: continuación 7 | Continuación 19 |
|---|---:|---:|---:|
| 2020 | 19 | +27,54 | +34,06 |
| 2021 | 14 | +31,99 | +31,21 |
| 2022 | 37 | +10,12 | +16,82 |
| 2023 | 15 | +17,67 | +14,29 |

64 pares BUY y 21 SELL. El diferencial fue positivo para ambos lados bajo ambas continuaciones. De los 148 intentos originales, 46 estaban fuera de horario y 17 no tuvieron control comparable. En los 85 pares se ejecutaron ambas aperturas. Los controles no se reutilizaron; distancia mediana 21 días, razón mediana entre volatilidad mayor y menor 1,042 (máxima 1,222).

**Límite de la interpretación:** las 17 aperturas ejecutables sin pareja dieron -10,58 y -8,02 USD frente a esperar, respectivamente, sin un control que permita calcular su diferencial. Las 85 parejas representan el 83,3 % de las 102 aperturas ejecutables, no su totalidad. No es una prueba de rentabilidad fuera de muestra ni de que el actor nativo seleccionara estas operaciones: son desacuerdos entre variantes. Tampoco constituyen 170 observaciones independientes: ambas continuaciones repiten los mismos casos y las trayectorias hasta cierre anual se solapan.

Siguiente falsación recomendada: congelar estas parejas y cambiar sólo el lado impuesto (BUY por SELL y viceversa) en ambos miembros de cada par. Publicar dirección original menos inversa con las dos continuaciones, incluidas las pérdidas y los rechazos. Distingue si el diferencial depende del lado propuesto o si también aparece al abrir al revés en las mismas horas. No seleccionar umbrales, modificar el actor ni ampliar TRAIN.

[Protocolo](PROTOCOL.md) · [Asignaciones selladas](seal.json) · [Resultados completos](RESULT.json).
Los cuatro archivos `plan-AAAA.json` contienen casos, controles y exclusiones; los cuatro `cases-AAAA.csv` contienen los saldos, costes y descomposición por continuación. El informe valida cada caso original contra 602 con tolerancia de 0,000001 USD.

Reproducción desde la raíz, con el entorno y archivos autenticados de 599/600:

```bash
set -e
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dest="$(mktemp -d)"
printf '%s\n' 2020 2021 2022 2023 | xargs -P4 -I@ python tools/role603_clock.py plan @ "$dest"
python tools/role603_clock.py seal "$dest"
printf '%s\n' 2020 2021 2022 2023 | xargs -P4 -I@ python tools/role603_clock.py score @ "$dest"
python -c 'import json,sys; from pathlib import Path; from tools.role603_report import report; print(json.dumps(report(Path(sys.argv[1])),indent=2))' "$dest"
```
