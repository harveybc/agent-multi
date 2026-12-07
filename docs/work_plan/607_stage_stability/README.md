# 607. La brecha en TRAIN está principalmente en la apertura

EURUSD H1, 2020–2023: 24.025 decisiones por cuenta, 198 horas propuestas,
18 cuentas independientes con 10.000 USD iniciales, una posición a la vez
y costes del motor. Los seis controles reprodujeron exactamente los libros
de 605. No se entrenó ni se puntuaron datos de 2024 o 2025.

| Señal estando plana (sin propuestas) | Gestor 7: neto USD | Gestor 19 | HOLD hasta salida obligatoria |
|---|---:|---:|---:|
| 7 | +87,13 | −207,45 | −307,04 |
| 19 | +7.130,16 | +6.305,26 | +6.354,81 |

Al pasar del actor nativo 7 al 19, la diferencia neta es +6.218,13 USD.
Promediando los dos órdenes de sustitución, cambiar la señal cuando plana
aporta +6.777,87 (13/16 trimestres positivos); cambiarla estando en
posición aporta −559,74 (7/16 positivos). No son beneficios realizables por
separado. Cada cambio incluye las oportunidades posteriores que ocupa o
libera y los cambios de tamaño derivados del saldo. El trimestre mide
cambio en equity, no sólo operaciones cerradas; no se reinicia el capital.

**Dirección en las propuestas.** En las cuentas continuas, el lado original
superó al inverso en 12–14 de 16 trimestres según la combinación. Frente
a dejar la señal nativa intacta la ventaja es bastante menor: por ejemplo,
+499,30 y +236,55 USD con ambas etapas de 7 y 19, respectivamente.
El control relevante para justificar intervenir es el nativo, no sólo el
espejo.

**Misma orden, distintos cierres.** De 198 horas con cuenta plana
estandarizada, 152 admitieron ambas direcciones y 46 ninguna. Diferencia
media original menos inversa por hora ejecutable: +16,96 USD con gestor 7,
+13,98 con 19 y +15,58 con HOLD. En el lado original, cambiar de gestor
7 a 19 dio −0,55 USD/orden: 9 mejoras, 9 deterioros y 134 empates al
centavo. En el inverso dio +2,43 USD/orden. Estas posiciones pueden
solaparse y sus ganancias **no** se suman como rendimiento de cuenta.

**Decisión.** Priorizar una prueba de apertura: distinguir desacuerdos
operar/esperar de BUY/SELL sobre el mismo estado plano y medir en cada
grupo neto de la primera orden y coste de oportunidad posterior, con
gestor fijo. El cruce no identifica por sí solo cuál de estas decisiones
explica la brecha, no prueba convergencia ni justifica operar con el
híbrido de mejor resultado en TRAIN. La regla de 606 sigue descartada.

[Protocolo](PROTOCOL.md) · [Resultados](RESULT.json) ·
[Equity por trimestre](quarters.csv) · [Posiciones emparejadas](positions.csv).

Reproducción en CPU, desde el checkout y con los insumos originales:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES="" /var/tmp/discrete-sac-probe-venv/bin/python tools/role607_stability.py "$(mktemp -d)"
```
