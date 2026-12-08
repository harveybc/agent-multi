# 610. Etiquetas densas de apertura, sólo TRAIN

Antes de entrenar, auditar todas las decisiones H1 de 2020–2023. Reutilizar
la misma semilla 7 y motor de 608; no puntuar 2024/2025. Una fila por hora
de decisión, tres ramas desde el mismo estado plano con 10.000 USD. Precio,
SL, TP, volumen y cierres obligatorios fijados por el motor. Después del
primer comando, las tres ramas reciben los mismos comandos de 7 hasta el
último paso de la semana FX o de TRAIN. Esperar sólo afecta al primer tick.

| Requisito | Comprobación antes de aceptar etiquetas |
|---|---|
| Cobertura | 24.025 claves únicas en orden; fechas y límites semanales iguales a 608 |
| Semántica | Registrar ejecutabilidad; un rechazo no es una etiqueta cero; ESPERAR no abre |
| Contabilidad | Neto semanal = neto de primera orden + neto posterior = saldo menos capital |
| Identidad | Contra los 3.648 casos de 608: ejecuciones, netos semanales, primera orden y recuentos posteriores de ambas ramas |
| Calidad | Victorias por año/semana y lado; ventajas, margen al segundo y empates (medio centavo); separar horas no ejecutables |
| Fragilidad | Estresar los costes de todos los trades de cada libro en −25 %/+25 %, manteniendo las ejecuciones; contar ganadores únicos que dejan de serlo. Escenario, no IC ni estimación de error real |

Las ventajas y resultados futuros son etiquetas, nunca entradas. Los
períodos de etiquetas se solapan: separar folds por semanas enteras,
sin usar etiquetas cuya liquidación sobrepase el corte. No sumar ventanas
como rendimiento de una cuenta. Este paso no entrena o promueve un actor.
