# Reproducción del par 548

El archivo local de entradas derivadas no cambia el almacén ni las recetas
de producción. Para construirlo, usar el entorno de 547 que reprodujo los
6.009.432 float32 del control (pandas 2.2.2, NumPy 1.26.4) y los mismos
archivos fuente y de productor; el script comprueba sus hashes:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m tools.role548_relative_data --lake "$LAKE" --builder "$OPTION3_BUILDER" --dest "$ROLE548_ARRAYS"
```

En el entorno PyTorch CPU de 541, con acceso al runtime y al checkpoint
532, desde la raíz de agent-multi:

```bash
python -m tools.role548_relative_refit "$ROLE548_ARRAYS"
python -m tools.role548_replay "$ROLE548_ARRAYS"
ROLE548_ARRAYS="$ROLE548_ARRAYS" python -m pytest -q tests/test_role548_relative_refit.py
```

Cada directorio de brazo contiene pesos del campeón con media y desviación
del objetivo por lado, predicciones sin normalizar (puntos básicos), historial
por época y recibo. Los coeficientes de movimiento son normas L2 por tensor
respecto al inicio común, no medidas de importancia causal. La columna
`restored` identifica la época restaurada en cada reducción de LR (0 si no
hubo reducción). El hash acumulativo del orden de los lotes comprueba el
emparejamiento hasta la última época común. Los comandos de entrenamiento
regeneran los archivos: usar un checkout separado para reproducir sin
sobrescribir los recibos publicados.

La transformación opera sobre cada indicador **antes** de la normalización
expansiva. La media y la desviación de las *etiquetas* se fijan con TRAIN,
no son las estadísticas expansivas de las *entradas*. Los 17 canales
tratados mantienen sus posiciones y familias, no su unidad económica. La
receta de entradas original sola no basta para inferir con el brazo relativo.
