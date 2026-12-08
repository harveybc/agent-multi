# 609. Selección de oportunidades en condiciones comparables

Desarrollo 2020–2023. Comparar sólo aperturas exclusivas de 19 frente a
aperturas exclusivas de 7. Sin entrenamiento, selección de pesos ni datos
de 2024/2025 en la puntuación. Usar los controles de 603: lado exacto, año
y trimestre, día y hora UTC, distancia máxima 42 días y razón máxima 1,25
entre volatilidades. Volatilidad = RMS de los últimos 24 retornos log H1
con longitud de una hora, hasta la barra cerrada inclusive. Elegibilidad
por reloj del motor. Emparejamiento sin reemplazo por máxima cardinalidad
y mínima distancia de log-volatilidad, con desempate temporal de 603.
No leer ganancias ni ejecuciones para escoger pareja.

Sellar el plan y después unir el libro 608. Estimando: ventaja causal
dentro del simulador de abrir frente a esperar en la hora seleccionada
por 19, menos la misma ventaja en la hora seleccionada por 7. No es un
efecto causal de identidad del actor entre horas. Para ambas horas, desde
10.000 USD, continuación 7 hasta fin de semana con costes. Separar primera
orden y efecto posterior; media por pareja con dos ejecuciones. Informar
horas no emparejadas, resultados fuera del soporte, desglose BUY/SELL,
anual y distribución de medias semanales (agrupadas por la hora de 19).
Sin sumar como cartera ni tratar semanas o parejas como independientes.
