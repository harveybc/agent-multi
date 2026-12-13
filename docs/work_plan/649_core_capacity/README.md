# 649: capacidad del núcleo después del fusionador

Pregunta: con los mismos extractores, fusionador de 16 canales y cabezal que
lee el último paso de 646, ¿añadir capacidad temporal mejora la validación
tardía de forma reproducible? El control es el brazo `last` de 646.
648 estudia otro factor (memoria en la entrada) y no es el control.

| Ancho interno | Parámetros añadidos | Alcance del bloque |
| ---: | ---: | --- |
| 2 | 96 | paso actual y los dos anteriores |
| 16 | 1.328 | idéntico |
| 128 | 53.520 | idéntico |

Un bloque residual causal sin atención; su última proyección empieza en cero.
Así, antes del primer gradiente la política debe reproducir el control con
la misma semilla. Se verifican las decisiones y las cuentas de FIT y monitor.
Se entrenan los cuatro especialistas de extremo a extremo; el mismo dispositivo
que en 646 atiende cada rol. Semillas: 7, 19, 43. FIT: 2020–2023; monitor: 2024.
No se usa TEST para este contraste.

Comparar BCE y Brier de cada rol contra el control y la referencia geométrica;
examinar también actividad, resultado de cuenta y estabilidad entre semillas en
épocas tardías. No sustituir convergencia por el mejor pico inicial. Se conservan
los registros por época y diagnósticos de pesos; no habilita ejecución semanal
ni selección de características por sí solo.
