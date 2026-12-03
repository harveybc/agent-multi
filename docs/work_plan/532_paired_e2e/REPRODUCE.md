# Reproducir el contraste 532

Usar el entorno de Torch de 525 con CUDA. Desde la raíz de agent-multi, las rutas de entrada son el runtime que contiene agent_plugins, el paquete USDJPY 508, el directorio de corridas 509 y el directorio de la receta USDJPY 512. El directorio RUN debe ser nuevo para un experimento independiente; repetir con el mismo RUN reanuda desde el último guardado completo. No apuntarlo a la carpeta del informe ni combinarlo con resultados de otro código.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tools.role532_paired_e2e "$RUNTIME" "$DATA_NPZ" "$JOBS509" "$MODELS512" "$RUN"
python -m tools.role532_replay "$RUNTIME" "$DATA_NPZ" "$JOBS509" "$MODELS512" "$RUN"
python -m tools.role532_archive "$RUN" --out "$ARCHIVE"
```

El primer comando recorre los cinco pares y al terminar evalúa los diez campeones. Cada cinco épocas guarda estado de red, optimizador, mejor estado, contadores e historial. El orden de lotes y el estado aleatorio de cada época se derivan de semilla y época, no del número de reinicios. La evaluación no puntúa 2021 durante el ajuste. El segundo comando comprueba por separado en CPU la lista de orígenes admisibles, el emparejamiento de pesos iniciales y las predicciones por origen de cada campeón GPU. El tercero recalcula el dictamen, intervalos, curvas y huellas antes de empaquetar los resultados; el recibo del replay queda en RUN/cold_replay.json.

Las cabezas son lineales 208→1. Se usa un encoder nuevo por semilla, no los pesos ajustados de un modelo con acceso previo a la entrada eliminada. El buffer fijo de fusión de 523, escalas y recetas sí se conservan. El optimizador ve directamente parámetros ordinarios de las redes activas, no una copia desacoplada de parámetros funcionales de TorchRL. No se entrena un actor ni un crítico.
