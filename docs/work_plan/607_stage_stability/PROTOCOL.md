# 607. Estabilidad de apertura y gestión

Diagnóstico en desarrollo, EURUSD H1, 2020-01-01 inclusive a 2024-01-01
exclusive. No puntuar 2024/2025, entrenar, cambiar pesos, umbrales ni
elegir trimestres por resultado. Usar las dos corrientes nativas selladas
en 600 y las 198 propuestas ya definidas en 605.

1. Cruzar señal cuando plana (7, 19), regla de apertura (nativa,
   propuesta original, propuesta inversa) y señal estando en posición (7,
   19, siempre HOLD). Una cuenta continua de 10.000 USD por combinación,
   un solo puesto, costes y salidas obligatorias del motor sin cambios.
   Reproducir los seis libros de 605 como controles de identidad.
2. Particionar el cambio en equity en 16 trimestres UTC, sin reiniciar la
   cuenta. Comparar las diferencias emparejadas, incluyendo su signo por
   trimestre. Separar la brecha entre semillas nativas por sustitución de
   cada etapa en ambos órdenes; repartir la interacción por mitades.
3. En cada hora propuesta, desde la misma cuenta plana de 10.000 USD,
   intentar ambas direcciones y evaluar cada posición con los tres gestores,
   sin reabrir. Verificar igualdad de ejecución, tamaño, SL y TP entre
   gestores y contabilizar rechazos. Medir el neto por operación en el
   soporte ejecutable común, sin sumar estos ejemplos como una cartera.

Los bloques son descriptivos, no réplicas independientes. La prueba no
explica por sí sola el resultado de 2025 ni califica un candidato nuevo.
