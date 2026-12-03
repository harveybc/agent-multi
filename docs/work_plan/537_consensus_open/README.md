# 537. USDJPY: la unanimidad no separó aperturas rentables del reloj

Protocolo fijado en `6c3b9221` antes del replay. La hipótesis fue que, si las cinco semillas del modelo completo coincidían sobre la dirección estacional H6, ese acuerdo podía anticipar un cambio explotable del **precio ejecutable**. A diferencia de 521, la regla admite ambos lados, no usa un ranking de ventas y puede abstenerse. No se reentrenó ni se ajustaron horarios, horizonte o umbral una vez conocidos los resultados.

| Período | Compras / ventas | Aciertos netos | Bruto USD | Neto USD (0,80 pb) | Neto USD (4 pb) |
|---|---:|---:|---:|---:|---:|
| Ene–jun 2022 | 8 / 24 | 11/32 | −84,75 | −117,64 | −220,04 |
| Jul–dic 2022 | 6 / 20 | 12/26 | +259,23 | +228,06 | +144,86 |
| Año | 14 / 44 | 23/58 | +174,48 | **+110,42** | **−75,18** |

Cuenta inicial y nominal fijo por operación: 10.000 USD (sin capitalización ni escalado por margen). Spread indicativo FXCM bid/ask al minuto y conversión JPY→USD al lado ejecutable. La comisión de 0,80 pb ida y vuelta es un escenario de 520, no el coste observado de la cuenta demo. Sin financiación (ninguna posición cruzó rollover) ni deslizamiento adicional. Retorno anual +1,10 %, DD realizado máximo 258,62 USD (2,58 % desde el pico); no mide DD intraposición. Las compras aportaron −28,51 USD (6/14 ganadas); las ventas +138,93 (17/44).

**Control y decisión.** No operar dio 0. Los 4.096 placebos con idénticos nominales, lados y duración tuvieron mediana +54,15 USD y p95 +605,19 USD; 1.787 igualaron o superaron la regla. El intervalo descriptivo semanal del neto anual fue [−508,60; +897,10] USD. Falló cada requisito de la regla de decisión: un semestre negativo, resultado inferior a p95 y límite inferior negativo. No promover, no buscar otro horario, no optimizar esta regla. El dato positivo del año no demuestra selección de oportunidades.

**Cobertura y auditoría.** 156 orígenes previstos, 103 puntuables, 45 abstenciones reales, 58 órdenes, ninguna entrada sin cotización. Las 53 ventanas no disponibles incluyen los 52 martes: en la receta 508 la sesión de características se inicia el martes a las 09 UTC y una ventana admisible requiere 24 horas continuas. Hubo además un jueves sin ventana. La prueba describe miércoles y jueves, no todas las sesiones. Todas las operaciones duraron 359 minutos desde el fill (entrada t+1 min, salida t+6 h). [Señales](signals.csv) escritas antes de cargar cotizaciones; [libro de slots](slots.csv) con bid/ask de entrada y salida; comprobación de tiempos contra 522 y de P&L/DD mediante una segunda implementación. Los [relojes](clocks.csv) son una referencia condicionada a exposición realizada, no una estrategia causal desplegable.

**Reproducir:** `python -m tools.role537_consensus_open` en el entorno de 532, con los pesos identificados en 534, dataset 508 y cache de cotizaciones 511; `python -m pytest -q tests/test_role537_consensus_open.py`. [Protocolo](PROTOCOL.md) y [resumen numérico](result.json). Este replay histórico no consultó 2024 ni ejecutó órdenes de broker.
