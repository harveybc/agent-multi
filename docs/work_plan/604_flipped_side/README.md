# 604. La dirección importa en las mismas horas

Las 85 parejas de 603, selladas antes de puntuar, se conservaron sin reemplazo.
Se invirtió exclusivamente el lado inicial en el caso y en su control. Se
ejecutaron todas las aperturas. Esperar dio el mismo saldo en ambos brazos
para cada hora y continuación (tolerancia de 0,000001 USD).

USD medios de saldo final por intervención con 10.000 USD iniciales, netos
de costes. «Caso» significa una hora de desacuerdo del grupo 7, no una orden
que el actor nativo necesariamente hubiese tomado. «Ventaja» compara el valor
de abrir en el caso frente a abrir en su control, cada uno respecto a esperar.

| Continuación | Caso vs esperar: original / inversa | Control vs esperar: original / inversa | Ventaja original | Ventaja inversa | Original menos inversa |
|---|---:|---:|---:|---:|---:|
| 7 | +10,29 / −15,15 | −8,66 / −0,85 | +18,95 | −14,31 | +33,26 |
| 19 | +12,67 / −13,75 | −9,92 / −0,31 | +22,60 | −13,44 | +36,04 |

En las horas de los casos, sin restar el control, el lado original superó al
inverso en +25,45 y +26,43 USD. En el contraste entre parejas, la orden
directa explica +37,41 y +35,87 USD y el efecto sobre las oportunidades
posteriores −4,15 y +0,16 USD. El contraste favoreció al lado original en
52/85 y 54/85 pares; estos no son porcentajes de órdenes ganadas.

| Año | Pares | Ventaja inversa (7 / 19) | Original menos inversa (7 / 19) |
|---|---:|---:|---:|
| 2020 | 19 | −31,89 / −28,52 | +59,43 / +62,58 |
| 2021 | 14 | −43,14 / −45,84 | +75,13 / +77,05 |
| 2022 | 37 | +7,46 / +8,83 | +2,67 / +7,99 |
| 2023 | 15 | −18,83 / −19,03 | +36,50 / +33,32 |

La dirección explica parte del contraste, pero no todo en 2022: ese año
ambos lados superaron a sus controles. Positivo también al separar por lado
original (64 BUY, 21 SELL). No hay confirmación prospectiva: son años TRAIN,
los actores fueron seleccionados con 2024 y las trayectorias se solapan.
No extrapolar a los 17 casos ejecutables sin pareja de 603.

Siguiente prueba recomendada: sin modificar pesos ni umbrales, aplicar las
propuestas originales en secuencia cronológica sobre una sola cuenta con
costes, sólo cuando la cuenta esté plana y las reglas permitan abrir. Usar
todos los desacuerdos del grupo 7, no sólo los 85 emparejados; comparar con
la misma política sin intervención y con lado invertido. Medir saldo, drawdown,
órdenes y oportunidades bloqueadas, no sumar futuros contrafactuales.

[Protocolo](PROTOCOL.md) · [Resultados numéricos](RESULT.json) ·
[Pares originales](../603_matched_clock/seal.json). Para reproducir desde la
raíz con el entorno de 602 y los mismos archivos de acciones:

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dest="$(mktemp -d)"
printf '%s\n' 2020 2021 2022 2023 | xargs -P4 -I@ python tools/role604_flip.py @ "$dest"
python -c 'import json,sys; from pathlib import Path; from tools.role604_report import report; print(json.dumps(report(Path(sys.argv[1])),indent=2))' "$dest"
```
