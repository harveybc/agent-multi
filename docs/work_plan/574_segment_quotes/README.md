# USDJPY H6: integrar segmentos, indicadores y ejecucion

**Decision:** conservar el muestreo del minuto condicionado a la geometria
de la vela para simulacion offline. No entrenar agentes con estas cintas.
Son cuatro diagnosticos terminados, no cuatro anos nuevos de mercado.

| Paso | Evidencia | Resultado |
|---|---|---|
| [574](574.json) | 360 bloques de tres segmentos en 2018-20; 118 bloques de contraste en 2021. Umbral ZigZag de 0,0009292 en log-precio. Regimen por terciles de volatilidad de bloque en ajuste. | Error absoluto de volatilidad de segmento: 1,355 pb condicionado vs 1,404 sin regimen. Es descriptivo: el diagnostico usa controles retrospectivos del bloque, no una senal negociable. |
| [574](574.json) | Dos cintas libres de 5.892 velas, 66 entradas calculadas con los productores de 547. | 5.538 filas conjuntas finitas por cinta, prefijo identico, ningun cruce bid/ask. Distancia Wasserstein marginal mediana de 0,180/0,206 IQR real; en la primera cinta la EMA200 difiere en 3,01 IQR. Depende del nivel de precio: no prueba por si sola una falla del indicador. |
| [575](575.json) | 1.254 origenes coincidentes. Los 64 vecinos y sus escalas solo ven 2018-20. Control real: 0 cotizaciones fuera de vela. | En la distribucion anterior 18,16 % de masa fuera; restringir a los vecinos admisibles dio soporte en 1.254/1.254. Energy score 0,77246 a 0,69131; IC95 del delta [-0,09389; -0,06916], bootstrap de 52 semanas. Usar extremos de la vela futura en inferencia seria una fuga; aqui solo se usa con una vela simulada ya construida. |
| [576](576.json) | 1.010/1.254 origenes con siete barras consecutivas y salida exactamente al inicio de H6. En ese soporte el open H1 final coincide economicamente con el fill M1 real (MAE 0 en ambos lados). | Neto medio BUY/SELL en pb: real +0,898/-3,176; sintetico A -0,190/-1,982; B +1,234/-3,512. Ambas cintas producen 1.010 fills admisibles. Son oportunidades hipoteticas, no operaciones de una cuenta. |
| [577](577.json) | 24 planes, mismo orden de segmentos y mismos extremos para donante intacto y reconstruido dentro de cada par. Comparacion de distribucion del movimiento bruto H6. | Reconstruir mejora en 8/24; delta pareado mediano +0,154 pb de distancia (positivo es peor). No demuestra que el orden sea la unica causa. |

**Alcance.** Las cintas recorren el reloj observado de 2021 con sus huecos,
no simulan la duracion ni los saltos a traves de esos huecos. Las 66 entradas
se calculan sobre las barras presentes; no se certifica paridad entre FXCM
y G10, ni con las ventanas de produccion. La restriccion por vela corrige
geometria y mejora una puntuacion conjunta, no prueba que se reproduzcan
la dependencia intrahoraria, el primer toque TP/SL ni el retorno de cuenta.

**Siguiente contraste:** mantener intactos los interiores de segmento y
comparar programaciones de signo, duracion y amplitud de varios pivotes
contra bloques horarios reales consecutivos de igual soporte. Evaluar H6
por hora de la semana y volatilidad con controles real contra real. No
seleccionar una semilla ni iniciar SAC por un promedio positivo.

**Reproduccion:** cola 569, IDs 574-577. El ejecutor verifica los hashes de
las fuentes; Python, NumPy y pandas son los del entorno del despachador.
Las pruebas de pivotes, huecos, precios y energia estan en
`tests/test_role574_segment_quotes.py`. Ver [protocolo](PROTOCOL.md).
