# 603. Controles de reloj sin desacuerdo para el grupo 7

Contraste retrospectivo dentro de TRAIN (2020-2023). Partir de los 148
intentos planos del grupo 7 de 601, sin usar sus ganancias ni fills para
emparejar. Comparador: oportunidades con consenso NOP de semilla 7, sin
desacuerdo nativo/fijo de 19, fuera de las horas de ambos grupos de 601.
Forzar el mismo lado del caso; no es el PnL de seguir el NOP del control.

Exigir en ambos la ventana de entrada del calendario. Volatilidad causal =
raiz de la media de cuadrados de los ultimos 24 retornos logaritmicos bid
de una hora completa, hasta el cierre observado inclusive, sin usar retornos
de fin de semana. Emparejar exactamente por ano/trimestre y dia/hora UTC,
con separacion maxima de 42 dias y razon de volatilidades entre 0,8 y 1,25.
Sin reemplazo; maximizar el numero de pares y, a igual cobertura, minimizar
la suma de distancias absolutas entre log-volatilidades (tiempo desempata).
Se permite un control anterior o posterior: es un diseno retrospectivo,
no una funcion que consulta controles futuros durante la inferencia.

Guardar y sellar todas las asignaciones antes de puntuar. Mantener sin
pareja los casos sin soporte; nunca reemplazar tras un rechazo del motor.
Primaria: pares con fill en ambos ticks, capital estandar 10.000 USD,
ventaja abrir-NOP hasta cierre anual con cada continuacion nativa congelada.
Comparar caso menos control en el neto, orden directa, efecto posterior,
bruto y costes. Control de paridad sobre los casos tratados frente a 602.
Informar cobertura, balance, anos y lados. No sumar futuros solapados,
no optimizar umbrales, no promover una estrategia ni reclamar causalidad.
