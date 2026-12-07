# Ventana de oportunidad: criterio para evaluar decisiones de trading

**Regla:** si una decisión cambia qué podrá hacer la cuenta después, evaluar
la orden aislada no basta para afirmar que la decisión mejora la estrategia.
En el [experimento 600](600_decision_ledger/README.md), el 22 de mayo de
2024 a las 14:00 UTC una venta ganó **19,11 USD**. Desde el mismo estado,
esperar dejó la cuenta **72,27 USD mejor** al final del período. Son dos
preguntas distintas; ambas cifras son correctas.

## Cuándo aplica

| Proceso | Alternativa que debe conservarse en la comparación |
|---|---|
| Apertura, abstención y arbitraje entre horizontes | Abrir ahora frente a esperar o ejecutar otra propuesta admisible. Esperar este tick no significa prohibir operar después. |
| Cierre temprano y reentrada | Cerrar ahora frente a mantener la misma posición. Ambos brazos pueden usar la ranura cuando quede libre. Un contraste sin reentrada sirve para aislar el efecto directo, no como único resultado. |
| Tamaño, SL/TP, cartera y rebalanceo | Comparar con el tamaño, barreras o asignación de referencia. Reproducir el margen y el capital compartidos; no sumar cuentas independientes si las órdenes compiten por el mismo balance. |
| Selección de características, entrenamiento, DEAP y selección de campeón | Si se alega una **mejora económica**, comparar las políticas resultantes en la cuenta con las mismas restricciones. MAE, acierto o pérdida de entrenamiento siguen siendo válidos para su propia tarea. |

Esto no obliga a simular una cuenta para probar un hash, la causalidad de una
entrada o la exactitud de un predictor. En esos casos basta indicar «no aplica»
y el motivo. Tampoco convierte la medida en una nueva entrada, recompensa por
tick o función de fitness por defecto.

## Cómo medirla

1. **Antes de ver el resultado**, fijar recurso escaso, estado inicial, acción
   A, alternativa B, política posterior, capital, horizonte de evaluación y
   regla de liquidación o valoración al final. B debe haber sido ejecutable
   en ese instante. El mejor pivote futuro sólo sirve como oráculo retrospectivo
   identificado, no como alternativa disponible en vivo.
2. Reproducir A y B desde el mismo tick, saldo, posición, barreras, órdenes
   pendientes y límites. Usar la misma trayectoria de mercado, reloj, reglas
   de ejecución, costes y, si hay azar, sorteos emparejados. Después del primer
   acto aplicar **la misma política**, no forzar las mismas órdenes: podrá
   actuar de forma distinta porque cambió el estado de la cuenta.
3. Medir la ventaja con signo: **Δ cuenta = patrimonio final con A menos
   patrimonio final con B**. Informar también Δ neto de la orden directamente
   afectada. La diferencia entre ambos recoge el efecto posterior: reentradas,
   oportunidades desplazadas y cambios de tamaño o salida. Publicar bruto y
   costes por separado y reconciliar el neto; no volver a restar una penalidad
   de oportunidad que la diferencia de cuenta ya incluye.
4. Para atribuir una diferencia entre políticas a varios ticks, sustituir una
   decisión cada vez y verificar que la suma reproduce ambos extremos. Repetir
   en orden inverso si importa el crédito individual: el total debe coincidir,
   pero la contribución por tick puede cambiar. **No sumar** las dos rutas ni
   los contrafactuales independientes como si fueran retorno realizable.

## Bloque para el protocolo y el informe

| Al diseñar el contraste | Al cerrar o auditar |
|---|---|
| Aplica / no aplica y por qué; recurso, A frente a B y continuación | Período y split, capital inicial, decisiones comparables y operaciones ejecutadas |
| Horizonte, valoración final, costes, semillas y tolerancia contable | Δ directo, Δ posterior, Δ cuenta en moneda y en puntos de retorno; enlace al libro por decisión |
| Controles: A contra A debe dar cero; reproducir las cuentas originales | Error de conciliación, sensibilidad al orden cuando corresponda y diferencias entre semillas o períodos |

Si aplica y falta el replay o no concilia, registrar **«efecto de cuenta no
verificado»**: puede publicarse la métrica local, pero no usarla como prueba
de mejora económica ni para promover el modelo. En *shadow* o demo, identificar
qué rama fue observada y cuál fue simulada; no presentar las dos como fills reales.

Referencias de uso: [ventaja de abrir frente a NOP](502_open_target/README.md),
[cierre con y sin reutilización de la ranura](560_frozen_account/README.md) y
[protocolo reproducible de atribución por decisión](600_decision_ledger/PROTOCOL.md).
