# 634. Libro estricto antes de observar una epoca

Ensayo tecnico D3, sin nuevos pasos de optimizador. Se recuperan los ocho
checkpoints reales de epoca 1 y semilla 7 de 633. Cada GPU reproduce todos los
logits FIT del recibo publicado, evalua el monitor y los ticks adicionales
del reloj antiguo. Ambas cuentas conservan los mismos precios, pesos, medias
FIT de conversion, riesgo de 629, costes y barras para liquidar posiciones.
En ningun caso se usan las barras de 2025.

| FIT | Reloj | Ordenes FIT | Neto FIT USD | Ordenes monitor 2024 | Neto monitor USD | DD max monitor |
|---|---|---:|---:|---:|---:|---:|
| 4 anos | Estricto | 6561 | -9433.85 | 1683 | -4966.45 | 50.16% |
| 4 anos | Anterior | 7160 | -9563.96 | 1760 | -5160.96 | 52.09% |
| 8 anos | Estricto | 3588 | -7897.22 | 898 | -4504.88 | 45.66% |
| 8 anos | Anterior | 3698 | -7967.69 | 975 | -4720.85 | 47.80% |

Capital inicial: 10000 USD por libro. Una epoca activa y negativa puede ser
el primer campeon tecnico: no es recomendacion ni candidato a promocion.
Estos resultados no son los de los checkpoints restaurados de 631.

## Prueba de aceptacion

- El simulador registra la secuencia de ticks realmente consultados; se contrasta
  con el reloj estricto recortado a las barras ejecutables del motor, por separado
  en FIT y monitor. El reloj de entrada y el de consulta son dos hashes distintos.
- Un segundo replay estricto sella el contenido esperado, incluidos acciones,
  equity, transacciones y el cuarteto de checkpoints. No se acepta el sello
  declarado por quien propone el libro. Es una comprobacion contra mezclas y
  alteraciones en un entorno local de confianza, no una firma criptografica
  ni una segunda implementacion del simulador.
- Se rechaza primero el libro real antiguo antes de que exista campeon.
  Se acepta el E1 real. Se inyecta a continuacion una propuesta de epoca 2 del
  reloj equivocado con 1500 USD mas que el campeon. No se entreno E2. Ambos
  contadores se preparan en 4 y 3 para que un reset accidental sea observable.
  Se comparan el estado completo del selector, los bytes de su ancla y las
  referencias de modelo/Adam y LR antes y despues de cada rechazo.
- Por historia se ejercitan seis rechazos: reloj original en frio, reloj
  incorrecto con mejora ficticia, reloj de entrada o de consulta del monitor
  alterado por separado, cuarteto incompleto y neto alterado. En el control
  positivo, una oferta ficticia compatible y mejor pasa a campeon 2.

[Evidencia de cuentas y controles](RESULT.json). Para repetir:
`DUAL_HOST=<host-dual> SINGLE_HOST=<host-simple> bash tools/run_role634.sh /var/tmp/role634.<nuevo> /var/tmp/role633.strict-01`.
Cuatro GPU en paralelo para inferencia; el replay y la barrera se ejecutan
en CPU al terminar los cuatro roles. Prueba focal: `pytest -q tests/test_role634_barrier.py`.

Limite: verificado en el punto de entrada del selector de este ensayo; no es
una integracion con un servicio de trading. Siguiente dependencia: dos folds
tecnicos con igualdad del paquete inicial fijo/afinado/reentrenado, bloqueo
de publicacion si no existe campeon y registro D5 por epoca. B0 y el refit
semanal siguen sin ejecutar.
