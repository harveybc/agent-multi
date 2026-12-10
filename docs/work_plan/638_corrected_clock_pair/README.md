# 638. Contraste original / reloj corregido, E0 y E1

**Resultado:** cambian los logits, pero no las decisiones de validación en ninguna de las dos historias ni épocas. Se conserva la corrección por exactitud del calendario, no por mejora económica. El candidato no se promovió. [Comparación y controles](PAIRED.json), [registros completos](RESULT.json), [curvas](comparison.png).

Cuatro expertos de clasificación EURUSD H1, arquitectura y 61 columnas sin cambios. Se reconstruyeron únicamente los dos canales corregidos de [637](../637_restore_availability/README.md) con su escalador TRAIN. Se verificaron las huellas de los tensores completos para 2016-19, 2020-23 y monitor 2024. La apertura y el cierre de las cuentas, los costes, las medias de payoff, los slots, las etiquetas maduras y su distribución coincidieron con el control. No se usaron semanas externas. El supuesto de disponibilidad histórica sigue siendo cierre de barra, no hora probada de recepción.

FIT H4: 2020-01-01 a 2024-01-01; H8: desde 2016-01-01. Monitor: 2024-01-01 a 2024-12-30, fin excluido. Escalador común según el contrato original; no se cambió su ventana para H8. Semilla 7, lote 512, AdamW, LR 0,0003 y weight decay 0,001. E0: ninguna actualización, todos los pesos iguales a la inicialización archivada. E1: una pasada completa sin reemplazo y con todos los componentes entrenables. Las etiquetas por rol, posición y horizonte no son observaciones de mercado independientes.

| Historia | Época | FIT original / corregido | Monitor original / corregido | Entradas monitor | Sharpe semanal monitor |
|---|---:|---:|---:|---:|---:|
| H4 | 0 | −92,2813 / −92,2813 % | −39,0146 / −39,0146 % | 646 | −3,4864 |
| H4 | 1 | −94,3385 / −94,3385 % | −49,6645 / −49,6645 % | 1.683 | −5,7997 |
| H8 | 0 | −99,5062 / −99,5062 % | −39,0101 / −39,0101 % | 646 | −3,4863 |
| H8 | 1 | −78,9722 / −78,9364 % | −45,0488 / −45,0488 % | 898 | −7,1558 |

Cada cuenta comienza con 10.000 USD; retornos acumulados después de costes. En H8 E1, FIT pasa de 3.588 a 3.590 entradas y gana 3,58 USD respecto al control; sigue perdiendo 7.893,64 USD. En monitor las huellas de acciones, ledger y equity son idénticas en los cuatro pares. Esto no implica que el modelo ignore los canales: en CLOSE_BUY a E1, el máximo cambio absoluto del logit de monitor fue 0,03607 (H4) y 0,01778 (H8).

| Requisito | Comprobación ejecutada |
|---|---|
| Impedir mezclar pesos y entradas | Ocho intentos de continuar desde el checkpoint E1 anterior rechazados por el entrenador por contrato distinto antes de cargar el modelo o llamar a AdamW.step. La continuación E0 corregida → E1 corregida sí pasó. |
| Cobertura y emparejamiento | En cada versión, H4 realizó 2.019 pasos y 1.032.814 visitas; H8, 4.438 y 2.270.676. Mismo orden por rol. Se comprobaron gradientes y cambios de pesos por grupo. |
| Descartar variación introducida por el procedimiento | Se reentrenó además la versión original en las mismas GPU desde su inicialización E0 mediante el mismo camino E0 → E1. 8/8 reprodujeron exactamente el estado de entrenamiento archivado y la huella de logits FIT de E1. No es una prueba entre semillas. |
| Parada y alcance | Fin preestablecido al terminar E1, no por paciencia ni por ReduceLR; los contadores están en el registro. Dos puntos no permiten evaluar meseta, sobreentrenamiento ni utilidad del reentrenamiento semanal. |

**Automatización:** `DUAL_HOST=<equipo-cierres> SINGLE_HOST=<equipo-venta> bash tools/run_role638.sh /var/tmp/role638.<nuevo> /var/tmp/role633.strict-01 /var/tmp/role637.final-01/clock`. Un rol por GPU. Tras el candidato, la evaluación económica en CPU y el reentrenamiento del control son independientes. El recibo pareado sólo se produce si se comprueban los ocho controles y los bancos de ambos brazos. Se puede revalidar sin reentrenar con `bash tools/run_role638.sh verify <salida-candidato> <salida-control>`. En la primera ejecución el cierre del control intentó leer RESULT.json en el directorio del control; los ocho controles habían terminado. Se verificaron independientemente con el directorio del candidato y los recibos originales, sin descartar ni sustituir ningún resultado.

**Siguiente:** llevar el contrato corregido a la calificación multisemilla de 618, manteniendo la distinción retrospectiva de D1 y verificando los prerrequisitos de despacho. Ni el cierre de esta prueba ni un buen punto aislado califican al modelo para ajustes semanales, DEAP o selección económica de entradas.
