# 636. Registro D5 por época: control sin entrenar y primer cuarteto estricto

Prueba técnica de [618](../618_weekly_qualification/BASE_CONVERGENCE.md), semilla 7, cuatro especialistas, 61 entradas, ventanas de 13 observaciones. FIT 2020-2023 (H4) o 2016-2023 (H8); monitor 2024-01-01 hasta 2024-12-30 excluido. La época cero se reconstruyó con el inicializador y se exigió la misma huella de parámetros que observó el entrenador antes del primer gradiente. E1 usa los pesos archivados de la pasada completa de 633, **no un segundo entrenamiento**. El FIT original recorrió 1.032.814 / 2.270.676 filas de etiquetas sumadas entre roles en H4/H8; no son ese número de ticks independientes. Los registros separan filas, visitas y ticks distintos por rol.

| Historia | Época | Retorno FIT acumulado | Retorno monitor acumulado | Entradas monitor | Sharpe semanal monitor |
|---|---:|---:|---:|---:|---:|
| H4 | 0 | -92,28 % | -39,01 % | 646 | -3,49 |
| H4 | 1 | -94,34 % | -49,66 % | 1.683 | -5,80 |
| H8 | 0 | -99,51 % | -39,01 % | 646 | -3,49 |
| H8 | 1 | -78,97 % | -45,05 % | 898 | -7,16 |

El saldo inicial de cada cuenta es de 10.000 USD. En H4, en monitor, el Brier baja para los cuatro roles, pero la política pasa de 646 a 1.683 entradas y pierde 4.966,45 USD netos en E1 (+192,59 USD brutos). En H8 no mejora el Brier de CLOSE_BUY. Es una disociación medible entre clasificación y utilidad económica, no una explicación de la divergencia de todo el entrenamiento.

| Requisito | Evidencia y control |
|---|---|
| Identidad y orden | Cada registro contiene los cuatro hashes de checkpoint, los bancos de salidas y el contrato de datos, el hash de configuración efectiva y del registro anterior. Se rechazan roles, semillas, épocas, contratos, pesos y coberturas discordantes. Los logits E1 coinciden exactamente con los de 634. |
| Resultados que puedan auditarse | En cada split: retorno neto acumulado y anualizado, DD, Sharpe de retornos semanales (incluye semanas vacías; nulo sin varianza), actividad por lado, costes y huellas de acciones, equity y ledger. Las cuatro cuentas E1 coinciden con 634. |
| Calidad del especialista | BCE, Brier y diez grupos de fiabilidad, cada rol y split, calculados con logits post-fit y etiquetas maduras. Para CLOSE se interpolan los ocho valores en la geometría de la posición antes de la sigmoide. Se conservan los gradientes y cambios de pesos muestreados originalmente; E0 no tiene gradientes ni pasos. |
| Selección y parada | E0 no se ofrece al selector. E1 es el primer candidato **elegible** por actividad, no un ganador contra E0. LR 0,0003, ambas paciencias a cero, sin restauración. El observador emite no evaluable; el motivo real de fin es el límite predeclarado de la prueba técnica, no paciencia. |
| Repetición | Dos evaluaciones, 4 GPU para los roles, 4 procesos CPU para las cuentas; coincidencia exacta entre ejecuciones de cuartetos, cuentas, diagnósticos por rol y selector en 4/4 registros. |

Registros y gráficas: [H4 E0](h4/epoch-0.json), [H4 E1](h4/epoch-1.json), [curva H4](h4/review/curves.png); [H8 E0](h8/epoch-0.json), [H8 E1](h8/epoch-1.json), [curva H8](h8/review/curves.png). En [configuración](effective.json), los campos heredados del manifiesto no activan SAC: el cálculo usa cuatro clasificadores y AdamW. Los pesos se conservan en los volúmenes de los experimentos; el repo registra sus hashes.

Repetir desde agent-multi con `DUAL_HOST=<host-dual> SINGLE_HOST=<host-simple> bash tools/run_role636.sh /var/tmp/role636.<nuevo> /var/tmp/role633.strict-01 /var/tmp/role634.strict-02`. Un fallo del flujo deja un indicador FAILED en el directorio de ejecución; las curvas de una ejecución fallida no califican.

**Siguiente:** cerrar qué evidencia de disponibilidad histórica admite D1 (recepción demostrada frente a disponibilidad supuesta al cierre); para el ejecutor de calificación verificar el registro multiepoca incluyendo restauración y parada, sin modificar la receta. B0 no se inició. No hay estimación de convergencia a partir de E0/E1.
