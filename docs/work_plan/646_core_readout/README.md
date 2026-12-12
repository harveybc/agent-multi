# 646: Localizar la brecha de los cerradores

Contraste H4 retrospectivo; no autoriza seleccion, despliegue o reentrenamiento semanal.
Usar A sin cuantizacion, etiquetas estrictas, soporte 2020-2023 y monitor 2024.
No usar 2025. No variar simultaneamente el numero de entradas, reloj ni optimizador.

| Pregunta | Control antes del ajuste | Evidencia |
|---|---|---|
| Cuanto aporta conocer la posicion? | Frecuencia de TRAIN por rol; luego por horizonte y tres coordenadas de posicion. Ningun dato de mercado como predictor. | BCE y Brier en ambos periodos; total de filas y ticks. |
| Importa leer el historial ya fusionado? | Ultimo slot frente a los 13 slots; ambas redes sin atencion ni bloques de nucleo, cabezal lineal con la misma geometria de cierre, mismos extractores y fusion entrenables. Inicializar los pesos de slots extra a cero; misma funcion inicial. | Tres semillas, cuatro especialistas; paso real por todas las etiquetas y evaluacion de cuenta, mismo selector que 645. |
| Donde se abre la brecha? | Trasplantes entre checkpoints de la misma semilla y arquitectura en copias, con controles intactos; mismas filas FIT/monitor. | BCE, logits, cambios de decision y comparacion de etapas; diagnostico, no promocion. |
| Atribucion a capacidad y optimizador | Primero resolver la comparacion minima. Luego un bloque con presupuestos de parametros posfusion logaritmicos, dimension fusionada constante. Solo despues probar profundidad y atencion separadas, y LR o decay de uno en uno. | Contar parametros entrenables; comparar distribucion de semillas y mesetas, no maximos. |

Guardar E0/1/5/10/20/50, campeon y ultimas 21 epocas. Un slot conserva la
historia causal en los extractores. Al leer toda la ventana cambia tambien
el numero de coeficientes del cabezal; no es un contraste a capacidad igual.
Las etiquetas determinan resultados despues del tick y nunca son entradas.

La referencia agrupa por horizonte y cuartiles FIT de distancia a SL, distancia
a TP (ambas escaladas por el riesgo de entrada) y horas hasta el corte. Usa
ocho pseudoobservaciones con la frecuencia del horizonte. No recalibra en 2024.
La tabla compara BCE y Brier sobre todas las filas de cada cerrador. Para evaluar
las redes, contrastar esas mismas metricas contra la referencia por rol en
E20/50/180 y en la ventana tardia de 20 epocas; informar cada semilla. Una
mejora de clasificacion no sustituye el libro economico ni su prueba de meseta.

El contraste de pesos usa E1 y la epoca representativa del mismo especialista.
Para cada grupo (frente, atencion, nucleo y cabeza) se prueban ambas direcciones:
implantar el grupo tardio en E1 y restaurar solo el grupo temprano en el modelo
tardio. El cribado usa 1024 ejemplos por horizonte y split. La confirmacion de
validacion usa todas las etiquetas y exige reproducir la BCE archivada de ambos
extremos dentro de 0.00002. No interpretar un efecto como independiente de los
demas pesos ni el cambio de signo del logit como accion ejecutada en cuenta.

Para construir la corrida usar `bash tools/stage_role646.sh <raiz-645> <salida-646>`
con un directorio de salida privado ya creado. Aplica el parche auditable solo a
una copia de las tres fuentes selladas de 645. En la copia, el supervisor conserva
el entrenamiento completo 645 y efectua la comparacion last/window en vez de
comparar cuantizadores. `run_role646_after_precision.sh` espera el recibo terminal
645 antes de iniciar. `role646_followup.py` lee los checkpoints publicados sin
modificarlos. `role646_full_monitor.py` permite reproyeccion en la GPU original
por direccion con NATIVE_MONITOR=1. Los valores experimentales se conservan en
el expediente privado; esta rama no hace operaciones en vivo.
