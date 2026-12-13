# Cobertura temporal por entrada

Auditoria retrospectiva y de solo lectura de 646. Usar el panel A y pesos E20
confirmados de ambos brazos, tres semillas y ambos cerradores. No modifica
la seleccion, el codigo de entrenamiento ni la asignacion de GPU.

Por columna, cambiar solamente el penultimo valor de la ventana por el ultimo.
Medir la activacion de salida de la rama en el ultimo slot; controlar igualdad
exacta para ramas pointwise. Una intervencion artificial puede romper relaciones
entre columnas: es una prueba de dependencia directa, no una simulacion.
Decodificar por ridge fijo la diferencia entre los dos slots desde los ocho
canales finales de la rama: 256 ventanas por ano FIT, 256 de monitor y el mismo
muestreo para todos los pesos. Correlacion entre entradas de un grupo no equivale
a memoria temporal. No tratar 12 checkpoints como 12 muestras independientes del mercado.

Con los centros y cortes FIT de 645, perturbar una sola columna (toda la ventana)
a 16 y 256 niveles escalares, sin modificar las protegidas. Contar movimientos
de signo conservado y giros estrictos de tres slots que no se vuelven empates en
el monitor. Son giros de la entrada observada, no eventos economicos ni una verdad
sin ruido. Publicar denominadores: para muy pocos eventos no elegir resolucion.
No evalua Gray/termometro ni mejora de trading. La compuerta causal y de retrasos
para candidatos de filtrado sigue siendo la de 641.

Ejecutar `tools/role647_encoder_probe.py <raiz646> <csv-privado-nuevo>` con
el entorno de H4, `PYTHONPATH=.:tools` y CPU. Proximo contraste: misma
codificacion con pointwise vs filtro causal en las ramas sin historia propia;
despues cambiar codificacion o filtrado de una familia por vez. Reentrenar
de extremo a extremo; no elegir economicamente por este sondeo de pesos.
