# 627. Origen del checkpoint, LR y error fuera de FIT

Diagnostico retrospectivo de la frontera 40 a 41 de 626, no seleccion de
hiperparametros ni calificacion B0. Una inicializacion, mismo monitor conocido.
Tres cuartetos nuevos y el cuarto verificado de 626; misma permutacion, RNG
de la epoca 40, lote 512, 2.551 actualizaciones por cuarteto, las 1.305.679
etiquetas FIT de 2020-23, 61 columnas, AdamW y weight decay 0,001. Cambian
solo (pesos, buffers y momentos Adam) de origen y LR. Cada experto se entrena
en la misma GPU que su control. Monitor 2024 hasta el 30 de diciembre exclusivo,
capital inicial por libro 10.000 USD, mismos costes, perfiles y arbitraje.

| Origen | LR | Neto FIT USD | Neto monitor USD | Entradas monitor | DD monitor |
|---|---:|---:|---:|---:|---:|
| 40 | 3e-4 | +10.955.929,45 | -3.419,04 | 1.355 | 35,50% |
| 40 | 6e-5 | +12.090.073,25 | -2.533,88 | 1.339 | 28,64% |
| 4 | 3e-4 | +8.788,95 | -2.928,84 | 897 | 30,80% |
| 4 | 6e-5 | +8.517,02 | -2.151,31 | 875 | 24,03% |

[Contabilidad y emparejamiento](FACTORIAL.json). Reducir LR mejora el neto
del monitor en +885,16 y +777,53 USD respectivamente. Volver al campeon mejora
+490,20 a LR alto y +382,57 a LR bajo. Interaccion -107,63 USD: no sumar
ambos efectos marginales como si fueran independientes. Ningun brazo supera
los -1.929,74 USD del propio campeon antes de actualizar. Son retornos simulados
con capitalizacion, no una prediccion de rendimiento.

**Localizacion en la cuenta.** [Cruce de aperturas/cierres](HYBRIDS.json);
controles diagonales identicos a ambos libros originales (hashes de equity y
acciones). Monitor: apertura/cierre 4/4 = -1.929,74; 4/40 = -2.216,08;
40/4 = -3.600,11; 40/40 = -3.374,35 USD. El deterioro por aperturas tardias
aparece con ambos juegos de cierres. Por el contrario, el efecto de cambiar
solo los cierres cambia de signo segun las aperturas. Incluye operaciones,
aciertos y neto separados para BUY y SELL. No son decisiones independientes
ni se puede sumar la cifra de los cuatro libros.

**Localizacion en el aprendizaje.** [Scores con etiquetas reales](CALIBRATION.json),
en la cuarta GPU sin entrenar. BCE menor es mejor. Comparador: probabilidad
positiva por horizonte estimada solo en FIT. AUC por horizonte evita que se
confunda discriminacion con mezclar escalas. Metrica auxiliar de igual peso
por tick-horizonte para que un tick con muchas posiciones no cuente mas.

| Rol | BCE FIT 4 / 40 | BCE monitor 4 / 40 | BCE monitor prior FIT | AUC monitor epoca 40 (min-max sobre horizontes) |
|---|---|---|---:|---|
| OPEN_BUY | 0,676 / 0,385 | 0,679 / 1,319 | 0,686 | 0,531-0,561 |
| OPEN_SELL | 0,681 / 0,349 | 0,692 / 1,479 | 0,691 | 0,520-0,523 |
| CLOSE_BUY | 0,343 / 0,169 | 1,159 / 2,498 | 0,692 | 0,561-0,578 |
| CLOSE_SELL | 0,363 / 0,156 | 1,126 / 2,687 | 0,693 | 0,557-0,589 |

En la epoca 40 el porcentaje equivocado entre filas con p<=0,1 o p>=0,9
es 43,3%-46,5% segun rol (no es la tasa sobre todas las filas). A igual peso
por tick-horizonte, BCE monitor de cierres BUY/SELL en epoca 40: 2,166/2,321;
FIT 0,254/0,237. Ponderar distinto la medicion no elimina la brecha; no se
ha probado aqui reponderar el entrenamiento. No se deduce una causa unica,
significacion entre semillas ni el efecto de aumentar historia.

**Siguiente prioridad:** separar cantidad de historia distinta de cantidad de
contrafactuales correlacionados. Contrastar 4 y 8 ejercicios reales con las
mismas 61 entradas, soporte temporal admisible, semillas emparejadas y registro
de cobertura/actualizaciones de 618; no declarar H8 valido si faltan origenes.
Evitar elegir un coeficiente calibrandolo en el mismo monitor de 2024.

**Reproduccion:** `DUAL_HOST=<dos-gpu> AUDIT_HOST=<auditor-gpu> MONITOR_REPLAY=<directorio-replay-620> bash tools/run_role627.sh <replica-622> <salida-626> <salida-vacia>`.
El directorio de replay es el subdirectorio llamado replay con los cuatro
NPZ sellados. Se requieren replicas y checkpoints por rol en los dispositivos
originales; rsync/SSH por clave. El launcher paraleliza fit en tres GPU,
diagnostico en la cuarta y cuatro cuentas en CPU; al finalizar los trabajos
reconcilia los cuatro brazos en cuatro procesos CPU. No cambia servicios,
seleccion de caracteristicas, ni inicia experimentos semanales.
