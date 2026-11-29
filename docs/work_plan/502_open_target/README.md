# 502. Etiqueta económica de un especialista de apertura

Hipótesis distinta de recalibrar un selector: la ganancia neta de la orden que se acaba de abrir puede tener distinto signo que el beneficio incremental para la cuenta frente a esperar. Antes de entrenar un especialista sobre la primera etiqueta, comprobar si las dos son intercambiables.

Protocolo: reutilizar todos los estados sin posición muestreados en las 149 semanas congeladas de 489. Forzar por separado NOP, BUY y SELL en el mismo estado. Después de esa decisión seguir el actor original hasta la liquidación semanal. Para BUY/SELL distinguir orden realmente ejecutada de intento rechazado. La etiqueta local es el neto de esa primera operación con su salida efectiva, no un cierre conocido de antemano. La etiqueta de cuenta es saldo terminal de esa rama menos saldo terminal de NOP. La diferencia entre ambas recoge tanto operaciones posteriores como las que la rama NOP pudo hacer en ese intervalo. No se llama pérdida pura de oportunidad ni se suma como si fuera una cartera.

Controles: cotejar las tres liquidaciones por estado con el archivo autenticado 489; verificar que la cuenta se reconcilia con los trades, que la dirección corresponde y que el padre no cambia. Publicar la fracción de signos opuestos (tolerancia 1e-6 USD), empates y medias, por dirección, separando 2020–2022 y 2023. Una inversión de signo reproducida refuta la equivalencia exacta; una diferencia de medias por sí sola no demuestra que una etiqueta sea aprendible. No usar 2023 como evidencia prospectiva del actor original. No hay ajuste de red, cambio de ventana, búsqueda de umbrales ni activación de trading.

## Resultados

1.788 estados sin posición, 5.364 liquidaciones cotejadas con 489 (tolerancia absoluta 0,000001 USD). Las dos direcciones fueron ejecutables en los mismos 1.401 estados; en los otros 387 no se abrió la orden solicitada. No se etiquetó un intento no ejecutado como una operación perdedora. Las cuentas arrancan cada semana con 10.000 USD; las medias siguientes ponderan por estado ejecutable, no por semana, y no son acumulables.

| Período | Apertura | Ejecutables / intentos | Signos opuestos | Neto de la orden (USD) | Ventaja de cuenta vs NOP (USD) |
|---|---|---:|---:|---:|---:|
| 2020–22 | BUY | 1.052 / 1.320 | 34 (3,23 %) | −3,69 | −4,22 |
| 2020–22 | SELL | 1.052 / 1.320 | 30 (2,85 %) | −4,52 | −4,82 |
| 2023 | BUY | 349 / 468 | 12 (3,44 %) | −2,33 | −2,19 |
| 2023 | SELL | 349 / 468 | 9 (2,58 %) | −8,66 | −7,56 |

En 2023, 11 operaciones individualmente ganadoras perjudicaron a la cuenta respecto a esperar, y 10 individualmente perdedoras la beneficiaron. En otros 15 pares al menos una de las etiquetas empató con cero.

**Chequeo complementario retrospectivo:** dar al oráculo el neto exacto de ambas primeras órdenes y cero para NOP. Elegir su máximo (desempate NOP, BUY, SELL) y medir cuánto dejó de obtener frente al mejor de los tres saldos terminales. El elegido fue estrictamente inferior por más de 1e-6 USD en 40/1.052 estados (2020–22) y 16/349 (2023). En 2023 el coste medio sobre todos los estados ejecutables fue 1,00 USD y el máximo 49,59 USD. No son decisiones de un modelo entrenado. La mayoría coincide, pero las etiquetas no son intercambiables y su discrepancia no explica por sí sola los problemas del actor.

**Decisión:** conservar las dos etiquetas para los especialistas. La ventaja de cuenta sobre NOP es el objetivo económico *bajo esta política de continuación*; el neto de la primera orden es control de atribución. Siguiente contraste antes de un entrenamiento completo: con idénticos estados, entradas, capacidad y particiones, comparar aprendizaje del neto local frente a la ventaja de cuenta y puntuar ambos sobre esta última frente a NOP y a una apertura de actividad comparable. Si no mejoran esos controles en datos posteriores al ajuste, no reabrir floating ni DEAP con ese evaluador.

[Resumen](summary.csv), [decisión del oráculo](oracle_check.csv), [ramas emparejadas](branches.csv.gz), [implementación](../../../tools/role502_open_target.py). Para reproducir desde la raíz, usar el intérprete, PYTHONPATH y entorno CPU fijados en [la ejecución 489](../../../tools/role489_queue.sh) y ejecutar `python tools/role502_open_target.py docs/work_plan/502_open_target`. No se necesita iniciar la cola de 489 si ya existe su archivo de semanas.
