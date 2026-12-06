# 597-598. Diagnostico funcional con pesos reales

No se entreno ni se promovio un modelo. No se cambio la ventana ni se uso test
para seleccionar pesos. Tres preguntas distintas, con tres denominadores:

## 597A. SAC 399 de tres acciones

TRAIN 2020-2023, validacion 2024. Dos trayectorias de entrenamiento de cuatro
anos, no cuatro entrenamientos anuales. Los puntos son la inicializacion, el
campeon registrado por el monitor original y el recovery de la epoca 40.
Sobre copias, intercambiamos cabezal, nucleo TCN y atencion posfusion en las
ocho combinaciones por semilla. El prefijo del actor no cambio. Cada combinacion
se simulo desde el inicio de la misma cuenta por split; los cambios de senal
se contaron ademas sobre las mismas 6.207 observaciones validas de 2024.
Las seis diagonales (inicial/campeon/final por semilla) reprodujeron operaciones,
histograma de senales y retorno (tolerancia absoluta 0,000001 puntos porcentuales)
en ambos splits. No son seis semillas independientes.

| Semilla | Epocas | TRAIN campeon / final | Validacion campeon / final | Operaciones val. | Cambios de senal |
|---:|---|---:|---:|---:|---:|
| 7 | 6 / 40 | +7,33 / +192,86 % | +14,28 / -2,75 % | 204 / 111 | 626 |
| 19 | 16 / 40 | +54,71 / +183,14 % | +0,83 / -14,31 % | 297 / 274 | 592 |

Partiendo del campeon, introducir solo el cabezal final da +9,36 / -2,26 %
en validacion (semillas 7/19); solo el nucleo, +1,80 / -9,35 %; solo la
atencion, +5,12 / -15,77 %. No hay un unico componente dominante en ambas
semillas. Ni siquiera el intercambio con peor retorno individual es siempre
el actor final. Esto localiza sensibilidad funcional, no demuestra por que el
optimizador llego alli. No es el compuesto de especialistas, no lo reemplaza.
Complementa el factorial de [400](../400_SAC_POLICY_FAILURES.md), no lo cuenta
como replicacion independiente: son las mismas trayectorias con un final posterior.
[Semilla 7](actor-7.json), [semilla 19](actor-19.json), [ejecutor](../../../tools/role597_actor.py).

## 597B. Regresor 568 USDJPY H6

66 entradas, 13 observaciones, representacion de 208 y dos margenes BUY/SELL.
5.600 ventanas 2018-2021; brazo extendido 7.701 desde julio de 2016. Mismo
monitor 2022 de 1.404 ventanas. Se comprobo el hash del paquete, la identidad
del campeon dentro de cada recovery, las predicciones archivadas y el MAE de
los extremos en ambos splits. El ultimo estado no era una restauracion en esa
misma epoca. El historial incluye restauraciones anteriores.

| Ajuste / semilla | Epoca campeon / final | MAE normalizado monitor campeon / final | Cambios argmax |
|---|---:|---:|---:|
| Original / 7 | 1 / 179 | 1,376287 / 1,376335 | 47 |
| Original / 31 | 100 / 180 | 1,376445 / 1,376469 | 31 |
| Extendido / 7 | 1 / 179 | 1,376330 / 1,376367 | 17 |
| Extendido / 31 | 2 / 179 | 1,376992 / 1,377120 | 55 |

El inicial da **1,376342** en todos. **Dos** campeones (ambos de semilla 7)
lo superan, por 0,000055 y 0,000012 respectivamente; ninguno de los finales
queda apreciablemente mejor (el original/7 queda 0,000007 por debajo).
El argmax es un diagnostico sobre cero y los dos margenes, no una cuenta ni
una prediccion de las ordenes del SAC. [Metricas y L2 por modulo](margin.json),
[ejecutor](../../../tools/role597_margin.py).

## 598. Cola negativa del retorno H6

Sobre las cintas de 21 h ya selladas y las mismas aperturas, sin regenerarlas:
umbral q = decil inferior de retorno H6 en los anos **previos** al observado.
Medida = promedio de max(q - retorno, 0), en pb por oportunidad, incluidos los
ceros. Es retorno de mercado, no PnL ni riesgo de una cuenta. Resultados de
simulacion: mediana de 24 semillas, no 24 mercados independientes.

| Ano | Ventanas | q (pb) | Real | Original | Mezcla 21 h | Solo bloques historicos |
|---:|---:|---:|---:|---:|---:|---:|
| 2020 | 847 | -23,21 | 2,402 | 1,612 | 0,961 | 1,274 |
| 2021 | 1.010 | -23,86 | 0,854 | 2,196 | 1,093 | 1,259 |

La mezcla infrarrepresenta la cola en 2020 y la sobrerrepresenta en 2021.
No procede corregirla multiplicando siempre la volatilidad por la misma
constante ni emplearla como historia adicional ya validada.
[Resultados por origen y semilla](tail.json), [ejecutor](../../../tools/role598_tail.py).

Siguiente contraste propuesto: aislar el efecto de la actualizacion del actor
frente al cambio en el objetivo del critico sobre los mismos lotes TRAIN,
desde los dos campeones. Medir margen de accion y cambios de decision antes de
gastar en otro refit completo; no elegir hiperparametros sobre estos dos anos
de monitor, ni confundir este diagnostico legado con un modelo candidato.
