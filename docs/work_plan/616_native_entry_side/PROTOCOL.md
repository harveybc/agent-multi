# 616. Lado en aperturas efectivamente ejecutadas por 7

Actores y seis cabezales finales sellados, sin entrenamiento, búsqueda,
2025 ni nuevas horas. Primario: en cada apertura real del actor 7 en el
simulador, clonar el estado plano exacto (saldo, restricciones, hora),
ejecutar BUY y SELL y volver al 7 al siguiente tick. Los dos lados deben
ejecutarse. Comparar neto de la primera orden (costes incluidos), y
secundariamente el diferencial posterior hasta fin de la semana de 610.
Sobre idénticas horas: elegir el mayor de los dos puntajes, aunque ambos
sean negativos; empate exacto conserva 7. Separar sustituciones con mayor
puntaje positivo y no positivo. Control: invertir siempre el lado nativo.
Reconciliar órdenes nativas individualmente y cuenta 611, reportar
cambios, BUY/SELL, cobertura y trimestres por hora de origen. Resultados
en TRAIN son descriptivos; contraste principal en validación 2024.

Secundario: reproducir una cuenta continua en el calendario histórico
fijo de aperturas nativas y nunca permitir otras. Si sigue ocupada,
conservar el gestor 7 y registrar la oportunidad perdida; no liquidar
antes ni recuperar horas. Verificar las horas ejecutadas como subconjunto
del listado inicial. Es un experimento de atribución con reloj de referencia,
no una política nueva para operar.
