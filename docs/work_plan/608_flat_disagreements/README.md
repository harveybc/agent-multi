# 608. La mayor diferencia está en qué aperturas se aceptan

EURUSD H1 2020–2023, 24.025 decisiones por cuenta continua, capital inicial
10.000 USD, gestor 7 y costes idénticos. Las señales proceden de los actores
nativos de 600. No son los 198 desacuerdos internos de la semilla 7 de 605.
Las dos cuentas de referencia reproducen saldo, operaciones, DD y costes de 607.

| Política con cuenta plana | Neto USD | DD máx. | Órdenes |
|---|---:|---:|---:|
| 7 en todo | +87,13 | 12,76 % | 1.114 |
| 19 sólo en NOP/dirección | +6.145,87 | 5,15 % | 1.164 |
| 19 sólo en BUY/SELL opuestos | +408,38 | 12,40 % | 1.115 |
| 19 en todo | +7.130,16 | 5,33 % | 1.168 |

La diferencia total fue +7.043,04 USD. Promediando ambos órdenes de
sustitución, operar/esperar aportó +6.390,26 USD (90,7 %, positivo en 13
de 16 trimestres); BUY/SELL opuestos aportó +652,77 USD (9,3 %, 12/16).
La interacción entre sustituciones fue +663,05 USD, repartida por mitades;
no son dos fuentes independientes de beneficio. Operar/esperar incluye el
lado propuesto por el único actor que quiso operar, no una habilidad de
selección de hora independiente de la dirección.

**Cambio puntual 19 menos 7** (USD medios por hora ejecutable): estado
plano común, un primer comando distinto, luego actor 7 para ambos hasta
el cierre de la semana o del período. No hay posiciones abiertas al corte.

| Desacuerdo | Horas | Ejecutables | Orden inicial | Órdenes posteriores | Total hasta cierre |
|---|---:|---:|---:|---:|---:|
| 19 abre, 7 espera | 1.604 | 1.379 | +3,24 | −0,35 | +2,89 |
| 19 espera, 7 abre | 2.003 | 1.368 | +2,69 | −1,54 | +1,15 |
| Ambos abren en lados opuestos | 41 | 34 | +20,31 | +4,50 | +24,82 |

Esperar evitó una pérdida inicial media de 2,69 USD, pero las oportunidades
posteriores redujeron esa ventaja a 1,15. Los cambios de lado valieron más
por caso, pero fueron escasos. Estas ventanas se solapan: sus medias no son
retornos de cartera ni estimaciones independientes. La diferencia posterior
incluye también desplazamientos y cambios de tamaño. Los dos actores
aprendieron en estos cuatro años; esto no demuestra generalización.

**Decisión:** antes de modificar el cierre o reentrenar, comprobar si la
ventaja de operar/esperar persiste al emparejar en TRAIN aperturas por lado,
hora y volatilidad causal, desglosando los casos sin pareja y la dispersión
por semana. No reutilizar 2025 para ajustar una regla.

[Protocolo](PROTOCOL.md) · [Resultados](RESULT.json) ·
[Trimestres](quarters.csv) · [Casos emparejados](cases.csv).

Reproducción: `CUDA_VISIBLE_DEVICES="" PYTHONPATH=. /var/tmp/discrete-sac-probe-venv/bin/python tools/role608_flat.py "$(mktemp -d)"`.
