# 630. Verificacion del entrenador emparejado tras reinicio

Ensayo tecnico no gobernante de 618. Los 36 archivos anuales de etiquetas,
el perfil anterior a 2016, el riesgo, el manifiesto y el tensor H8 de 628/629
se verificaron por hash despues del reinicio del host de datos. No se repitio
DEAP. H4/H8 contienen 24.026/48.066 ventanas FIT, 13 x 61 cada una.
No se uso el monitor para entrenar, seleccionar ni calcular medias de conversion.

| Requisito | Evidencia | Limite |
|---|---|---|
| Consumir entradas crudas y targets corregidos | [Recibos](RESULT.json). Mismo bucle de entrenamiento de 622, con cargador de 629 y un observador opcional. Cuenta exactamente una visita por fila FIT, sin cortar el ultimo lote. Hash de inicializacion identico por rol entre H4 y H8. | Una epoca tecnica, BCE binario del signo de la ventaja; no es SAC ni B0. |
| Gradiente real, no solo movimiento por AdamW | En el primer lote, central y ultimo, se verifica gradiente de la entrada, modo training y gradiente finito de cada parametro. Gradiente agregado y cambio de peso no nulos para 22 branches, fusion, atencion, 2 bloques del nucleo y cabeza. | Particion de 27 grupos; no afirma que cada escalar individual sea identificable. |
| Restauracion | Otro proceso carga el checkpoint de la misma GPU para repetir los cinco lotes finales. Igualdad exacta de pesos, Adam, cursor, orden, RNG y proyecciones FIT. | No prueba reanudacion tras un corte a mitad de escritura ni restauracion semanal de campeon. |
| Sufijo alterado | [FUTURE.json](FUTURE.json). Escalador fijo, panel publicado de 61 columnas desplazado solo despues del corte 2024-07-01. Las 3.090 ventanas previas del monitor coinciden exactamente. Lotes de 128 ticks antes y despues, cuatro horizontes y ocho checkpoints: maximo cambio previo cero en todos; efecto posterior no nulo en todos. | Prueba desde columnas publicadas hasta logits, no del feed externo ni de la decision economica final. |
| Reloj de los cuatro cruces | [CLOCK.json](CLOCK.json). Comparacion H1 vs dos M30 en todos los slots, por split. En el prefijo la hora de barra 2016-09-02 17:00 UTC no se reconstruye con dos M30 en los cuatro cruces y afecta una ventana por cruce. En el FIT comun, USDCHF tiene 104 ventanas afectadas; en monitor 13 por cruce. | No sumar ventanas entre cruces. No prueba recepcion contemporanea ni examina las 257 barras de calentamiento en cada slot. No rellenar con cero ni excluir en secreto. |

Semillas tecnicas de 622: pesos 621 + indice de rol y permutacion 7621 +
indice; independientes por rol, emparejadas entre historias, no son las tres
semillas de B0. AdamW, LR 0,0003, weight decay 0,001, lote 512, cabeza de
ancho 8, atencion causal y doble TCN. Sin parada ni seleccion en una epoca.

| Rol | GPU | Filas visitadas H4 / H8 | Actualizaciones H4 / H8 |
|---|---|---:|---:|
| OPEN_BUY | 4070 | 76.196 / 152.468 | 149 / 298 |
| OPEN_SELL | 4090 | 76.196 / 152.468 | 149 / 298 |
| CLOSE_BUY | 5070 Ti | 494.785 / 1.025.780 | 967 / 2.004 |
| CLOSE_SELL | 5090 | 475.384 / 1.029.707 | 929 / 2.012 |

Reproducir desde un checkout de este commit con los pins locales:
`DUAL_HOST=<doble-gpu> SINGLE_HOST=<una-gpu> bash tools/run_role630.sh /var/tmp/role630.<id-nuevo>`.
Mantiene pesos y registros locales; solo la evidencia agregada se publica.
Siguiente: contrastar las horas excepcionales y su disponibilidad contra fuentes
fechadas, sin cambiar el soporte; integrar cuenta, restauracion y barrera de
epocas emparejadas bajo riesgo 629 antes de admitir B0. No se califico
convergencia ni se autorizaron DEAP de estrategia, floating o refit semanal.
