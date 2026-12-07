# 605. Una sola cuenta cronológica

Principal: 2020–2023 sin reinicio, capital inicial 10.000 USD. Diagnóstico:
cuatro años por separado desde el mismo capital, no sumar sus rendimientos.
Para ambas continuaciones (7 y 19) usar todos los desacuerdos NOP/dirección
de las señales nativa y fija 7, sin seleccionar por posición previa, fill,
resultado económico o emparejamiento. BUY vs SELL sin NOP no pertenece a
este contraste. Intervenir sólo con la cuenta plana: comparar nativo sin
cambios, dirección propuesta y dirección inversa. En posición, aplicar
siempre la señal nativa, incluso si ello cierra. El motor decide admisión,
tamaño, barreras, costes y liquidación; no reintentar una señal perdida.

Publicar retorno neto, máximo drawdown de equity observada, operaciones,
propuestas bloqueadas por ocupación y rechazadas en plano. Separar diferencia
de neto de operaciones abiertas en ticks propuestos y resto del libro (no
crédito causal individual). Conciliar bruto menos costes y saldos del control
con 601. No entrenar, optimizar ni promover.
