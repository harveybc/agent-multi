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

**Reproducir:** crear una salida vacia con `mktemp -d /var/tmp/role626.XXXXXX`;
ejecutar `DUAL_HOST=<equipo-dual> bash tools/run_role626.sh supervise <replica-622> <salida-625> <salida-nueva>`.
Se necesitan las dos replicas originales con los checkpoints por rol en el mismo
dispositivo. Las aperturas se serializan en una GPU y los cierres avanzan en
paralelo en otras dos. El directorio contiene `grant-N.json`, `result-N.json`
y los recibos de frontera; al terminar se escriben `CURVE.csv`, `CURVE.png`,
`REVIEW.json` y `FINAL.json`. La ausencia de FINAL no significa exito.
