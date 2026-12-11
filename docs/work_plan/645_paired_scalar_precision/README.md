# 645: Resolucion escalar de las 61 entradas

Contraste retrospectivo H4 aprobado, no una calificacion semanal. El diagnostico
644 intervenia entradas con pesos congelados. Aqui cada brazo aprende desde la
misma inicializacion de su semilla, con gradientes en toda la red. No evalua
Gray, one-hot, termometro ni expansion de canales: siguen entrando 13 x 61
escalares float32. Los bits describen niveles, no precision aritmetica GPU.

| Brazo | 47 canales numericos | 14 protegidos |
|---|---|---|
| A | Escala original sin cuantizar | Identicos |
| B | Hasta 256 niveles | Identicos |
| C | 12 sensibles hasta 256, otros 35 hasta 16 | Identicos |

FIT 2020-2023, monitor 2024 en el reloj 638, mismas etiquetas por rol,
mascara, riesgo, simulador, topologia, AdamW y selector. Semillas 7, 19,
43 emparejadas. Comparar en los mismos dos dispositivos por rol, incluso A.
Los pesos 643 no inicializan estos entrenamientos.

## Calibracion anterior a la evaluacion

- Con todas las ventanas de FIT se calculan cortes por cuantiles y centros por
  media condicional. Las observaciones repetidas en ventanas cuentan con esa
  multiplicidad. Si hay pocos valores distintos, se conservan los niveles
  observados. Fuera del rango se usa el centro extremo.
- En 128 ventanas uniformemente espaciadas de cada ano de FIT, intervenir una
  entrada a la vez a 16 niveles y medir el cambio absoluto medio del logit.
  Usar los cuatro pesos 638 de la primera epoca de semilla 7, sin restauracion
  ni seleccion posterior. Promediar rangos por rol, desempatando por orden de
  columna. Es una regla de cribado, no un optimo individual de cada entrada.
- Los prefijos protegidos son cal., ev., rg.gmm., hb.r1.phase y
  px.hours_since_session. La igualdad es exacta. Sellar columnas, centros,
  posiciones elegidas, pesos fuente, relojes y hashes por panel antes del ajuste.

## Entrenamiento y lectura

E0 es inicializacion, no entrenamiento. Cada epoca siguiente visita todas las
filas de los cuatro especialistas. Batch 512, LR inicial 0.0003; se conserva
el selector 643, incluyendo restauracion con Adam y reduccion de LR. Se
exigen repeticion independiente de E1 para la primera semilla de cada brazo,
libros nativos FIT/monitor por epoca y un diario recuperable. Se guardan
instantaneas E0, E1, campeon y ventana final, ademas de normas y cambios por
componente en cada epoca, distinguiendo salto de restauracion y ajuste real.

Los tres brazos se intercalan; no se detiene uno porque otro empiece mejor.
Parada permitida desde E180 con paciencia agotada y meseta activa, tope E2000.
Usar el representante tardio de 618 y la concordancia entre semillas de 639.
Si falta reproducibilidad en A o su comparador, la diferencia es inconclusa.
Publicar en el expediente privado las diferencias emparejadas, junto con
actividad, drawdown, Sharpe y BCE/Brier por rol, no solo el mejor retorno.
No hay promocion, seleccion flotante, DEAP ni ejecucion de ordenes.

Implementacion: `tools/role645_inputs.py`, `tools/role645_worker.py`,
`tools/role645_campaign.py`. Este ultimo recibe el directorio privado de
la campana (con panels/manifest.json), el alias SSH de dos GPU y el directorio
643 con los recibos E0 que autentican el control. Usar un snapshot inmutable
del codigo y el entorno de H4; relanzar los mismos argumentos para recuperar
la ultima epoca confirmada. Los datos y resultados no se suben al repositorio.
