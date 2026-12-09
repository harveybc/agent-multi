# 626. Recuperacion en frontera de epoca con scheduler real

Ensayo de infraestructura H4; no califica convergencia ni abre B0. Parte de
los cuatro checkpoints de la epoca 3 de 625, comprueba los recibos publicados
y conserva TRAIN 2020-2023, monitor 2024, 61 entradas, AdamW, 512 por lote,
1.305.679 etiquetas por epoca y coste del motor nativo. El monitor real elige
el campeon solo con actividad >2 entradas/semana. No se inventa una meseta.

| Contrato | Experimento | Prueba exigida |
|---|---|---|
| Reinicio entre epocas normales | Continuacion de referencia desde 3; salida intencional del coordinador con codigo 75; supervisor inicia otro proceso | Nueva decision identica, cuatro checkpoints finales iguales por contenido (modelo, buffers, Adam, LR, ambos RNG, orden y cursor), hashes de proyecciones y ambos libros identicos. |
| Restauracion tardia | Desde epoca 4 hasta primera reduccion natural. Gracia 20; paciencia LR 20; factor 1/5, piso 4,8e-7. Ante reduccion repetir la prueba de reinicio con el campeon real | Pesos y Adam del campeon, RNG y permutacion segun la linea temporal actual, LR nuevo antes del primer lote. Mismos estados y libros que la continuacion de referencia. |
| No contar dos veces | Referencia en directorio aparte, una sola fila canonica por epoca, barrera tras el cuarteto | La referencia no alimenta el scheduler ni la curva. Una discrepancia detiene el ensayo. |
| Fin definido | Si no aparece reduccion hasta la observacion 100, registrar no observada. Si aparece en 100, comprobar la actualizacion 101 | No inferir convergencia, estabilidad entre semillas ni robustez ante apagado fisico. El corte inducido ocurre en una frontera sellada, no durante escrituras parciales. |

**Primer resultado:** [epoca 4](EPOCH4.json). Los cuatro roles reproducen el
estado completo de la referencia en un proceso nuevo y en una sola epoca
canonica. Cuenta inicial 10.000 USD: FIT +6.384,87 USD con 3.917 entradas;
monitor -1.929,74 USD con 853 entradas. Esta diferencia no demuestra convergencia.
La reduccion tardia **no** esta acreditada por la epoca 4.

**Cierre del ensayo:** [recibo final](FINAL.json), [instruccion para la epoca
41](GRANT41.json), [resultado por rol](EPOCH41.json), [curva CSV](CURVE.csv)
y [grafico](CURVE.png). Al final de la epoca 40 se agoto la paciencia de LR:
se restauro el campeon activo 4, con sus momentos de Adam, y se paso de 3e-4
a 6e-5. El cursor y el RNG continuaron desde 40. Tras reiniciar el coordinador
se obtuvo la misma epoca 41 que en la rama de referencia. Se reabrieron en CPU
los checkpoints de ambos equipos para verificar los hashes de los origenes y
la igualdad del estado final de los cuatro roles, incluidos los dos RNG, el
optimizador y los lotes. Otro replay nativo de las proyecciones guardadas dio
los mismos libros, incluidos los hashes de acciones y patrimonio. La curva
contiene 42 observaciones contiguas, de 0 a 41 inclusive, sin duplicar referencias.

| Epoca | Neto FIT (USD) | Neto monitor (USD) | Entradas monitor | DD monitor |
|---:|---:|---:|---:|---:|
| 4 (campeon) | +6.384,87 | -1.929,74 | 853 | 20,94% |
| 40 (antes de restaurar) | +12.036.688,59 | -3.374,35 | 1.342 | 35,37% |
| 41 (tras restaurar y actualizar) | +8.517,02 | -2.151,31 | 875 | 24,03% |

El monitor recupero 1.223,04 USD contra 40, pero quedo 221,57 USD por debajo
del campeon. El gran neto FIT de 40 no se reprodujo en monitor. Esta prueba
no separa el efecto del LR del efecto de volver al campeon y no demuestra
convergencia ni rentabilidad. Termino al cumplir el objetivo de recuperacion,
no por early stopping; el [observador de convergencia](REVIEW.json) no califica
una trayectoria de esta longitud.

**Reproducir:** crear una salida vacia con `mktemp -d /var/tmp/role626.XXXXXX`;
ejecutar `DUAL_HOST=<equipo-dual> bash tools/run_role626.sh supervise <replica-622> <salida-625> <salida-nueva>`.
Se necesitan las dos replicas originales con los checkpoints por rol en el mismo
dispositivo. Las aperturas se serializan en una GPU y los cierres avanzan en
paralelo en otras dos. El directorio contiene `grant-N.json`, `result-N.json`
y los recibos de frontera; al terminar se escriben `CURVE.csv`, `CURVE.png`,
`REVIEW.json` y `FINAL.json`. La ausencia de FINAL no significa exito.
