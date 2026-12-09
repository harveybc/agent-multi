# 622. Reanudacion distribuida de los cuatro expertos H4

**Pregunta:** si se distribuye el cuarteto entre tres equipos, se escribe un checkpoint durante la epoca y un proceso nuevo retoma el resto, ¿cambian las decisiones o la cuenta? Esta es una prueba de infraestructura, no B0 ni una comparacion economica de modelos. [Antecedente 621](../621_h4_timing/README.md).

| Recurso | Trabajo independiente | Criterio de aceptacion |
|---|---|---|
| CPU coordinadora | OPEN_BUY y OPEN_SELL en paralelo: 149 lotes completos o parciales por rol | Reinicio antes de los ultimos cinco lotes: mismo orden, AdamW, pesos, RNG y salidas sobre todas las ventanas. |
| CPU del equipo con dos GPU | CLOSE_BUY: 1.113 lotes | Identica regla; 569.834 contrafactuales de FIT. |
| Tercera CPU | CLOSE_SELL: 1.140 lotes | Identica regla; 583.453 contrafactuales de FIT. No se reserva la GPU de ese equipo. |
| Tres GPU simultaneas | Prueba CUDA con el encoder y cabeza reales, entradas generadas; continuacion en proceso nuevo. Medicion separada de lote 512 con datos ya en GPU, ocho lotes de calentamiento, tres bloques de 32 por tipo de cabeza. | Identidad en el mismo dispositivo tras reanudar. No se requiere igualdad numerica entre modelos de GPU ni se deduce PnL de esta prueba. |
| CPU coordinadora despues de la barrera | Juntar por rol, replay nativo de TRAIN y monitor en los dos casos | Mismas operaciones, acciones y equity a cada paso por hash; comparacion separada con 621, sin promediar semillas. |

**Procedimiento:** se recorre la permutacion completa de las 1.305.679 etiquetas de cuatro ejercicios reales (no cuatro copias de la misma muestra). En la rama de referencia se guarda un punto de reanudacion y se continua; un proceso distinto abre ese punto, restablece modelo, Adam, RNG y cursor de la permutacion y completa los lotes restantes. No es una prueba de apagado fisico, reinicio en mitad de una escritura o convergencia. Los lotes de CUDA del test de reinicio son de 128; la medicion separada de coste usa 512. Se conserva el arbitraje y la misma semantica de cierre del 404. Se prueba paridad de logits, gradientes de entrada y parametros de su cabeza de clasificacion portable frente a la original.

**Ejecucion:** `DUAL_HOST=<equipo-dos-gpu> CPU_HOST=<equipo-cpu> bash tools/run_role622_distributed.sh <directorio-H4-620>`. Se necesita SSH por clave, rsync, el Python del proyecto en los equipos y los dos JSON fijados de arquitectura/receta. Cada ejecucion crea un directorio independiente en cada equipo; no toca los checkouts de trabajo. Envia las ventanas y una copia aislada del reloj y etiquetas con hashes. No lee embeddings congelados como entradas neuronales. Los roles arrancan en paralelo; referencia y reanudacion de cada rol son secuenciales. Un fallo no autoriza el replay consolidado ni una campana de entrenamiento.

**Hallazgo operativo:** el primer despliegue encontro dos diferencias en el equipo con dos GPU: el import del antiguo SAC fallaba y el archivo local del reloj no era el fijado. Se aislo la cabeza de clasificacion de esa dependencia, se verifico su paridad y se envio el archivo correcto, sin cambiar hashes ni sobrescribir la cache local. El primer [resultado](FIRST.json) incluye el reintento. No confundir reproducibilidad operativa con estabilidad entre inicializaciones independientes.

**Siguiente uso de los recursos:** cuando la receta y los controles de admision de 618 esten cerrados, medir una epoca real GPU con cuentas y registros completos. Para una primera asignacion, colocar los dos cierres en las dos GPU mas rapidas y las dos aperturas en la tercera. Validar el tiempo completo antes de proyectar el de B0. Este driver no inicia las tres semillas ni la evaluacion semanal.

**Repeticion sin intervencion:** [RESULT.json](RESULT.json). Desde la creacion del
directorio hasta el recibo final: 226 segundos (incluye transferencia y ambas ramas).
Cuatro pares reales en CPU y tres pares sinteticos en CUDA completados. Libros
identicos tras reanudacion y frente a 621: 1.260 operaciones FIT, 50 en monitor,
delta neto 0 USD en ambos. No comparar los 226 segundos directamente con los 190
de 621: aqui se incluyen procesos adicionales, red, controles CUDA y dobles libros.
Medianas de cierre en la repeticion: 16,33 ms (5090), 17,73 ms (5070 Ti) y
33,85 ms (4070). La ruta critica teorica de kernels es 19,73 s; aun no hay
tiempo completo de una epoca real distribuida en GPU.

El estimador del lanzador compara las 81 asignaciones de cuatro roles indivisibles
a tres dispositivos. Dentro de un dispositivo los trabajos son secuenciales; entre
dispositivos importa el tiempo del mas lento, no la suma de tiempos. Solo usa
milisegundos de un lote residente. Excluye transferencia, I/O, inferencia, cuentas,
restauraciones y contencion con otros trabajos.

La 4090 no participa. No usar cuatro ordenadores logicos como cuatro semillas,
ni presentar la igualdad de una reanudacion en un dispositivo como igualdad entre
GPU o como convergencia. Codigo: [orquestador](../../../tools/run_role622_distributed.sh),
[reinicio](../../../tools/role622_restart.py), [libros](../../../tools/role622_ledger.py),
[pruebas de paridad de cabeza y asignacion](../../../tests/test_role622_restart.py).
