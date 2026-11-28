# 500. ¿En qué paso se sobreestima una apertura?

EURUSD, 2020–2024. Se mantuvieron los modelos, ventanas, costes, reloj y reglas de 499. No se usó 2025. Son **USD netos por decisión, al tamaño que correspondería a una cuenta de USD 10.000**. No son ganancias acumulables: las alternativas de un mismo instante se excluyen y las de instantes sucesivos pueden solaparse.

| Paso | Instantes | Previsto | Realizado | Previsto menos realizado | Cambio de la brecha [IC descriptivo 95 %] |
|---|---:|---:|---:|---:|---:|
| Media de BUY y SELL × 6, 24 y 48 h | 17.987 | −10,07 | −10,05 | −0,03 | Referencia |
| Dirección elegida; media de sus tres escalas | 17.987 | +17,21 | −8,33 | +25,54 | +25,57 [+14,23; +36,18] |
| Mejor escala según el selector | 17.987 | +44,62 | −5,61 | +50,23 | +24,69 [+19,78; +29,72] |
| Sólo puntuación neta positiva, incluso con cuenta ocupada | 12.496 | +78,66 | −4,21 | +82,87 | +32,64 [+19,75; +46,05] |
| Apertura efectiva, una posición y sin pausa adicional | 537 | +77,87 | −2,06 | +79,94 | −2,94 [−19,49; +14,42] |

El selector elige lado con su estimación **bruta** y escala con su puntuación **neta**. La tabla evalúa todo en neto para mantener la unidad. En los tres primeros pasos se trata de los mismos instantes; los dos últimos condicionan sobre subconjuntos, no miden el efecto causal de cambiar un umbral. El error medio inicial casi nulo puede ocultar errores de signo opuesto, no demuestra calibración por alternativa.

**Control sobre las 537 aperturas exactas.** Una vez fijados sus instantes y el lado seleccionado, la media equiponderada de las tres escalas prevé +48,43 USD y realiza +0,93. La escala que el selector prefiere prevé +77,87 y realiza −2,06: elegirla añade **+29,44 previstos y −2,99 realizados** en promedio. No es el retorno de una estrategia a tres escalas: cambiar la salida también cambiaría las próximas oportunidades.

**Control de composición.** Para cada año se conservaron las frecuencias observadas de elección de cada lado y escala, pero se aplicaron como pesos constantes en todas sus horas. En 2023 eso da una brecha de +32,21 USD frente a +101,27 con la elección real en cada instante. En los cinco años la elección de escala y lado dependiente del instante tiene mayor brecha que su mezcla fija. El resultado no se explica sólo porque una escala fuera popular.

**Dictamen.** El optimismo aparece al elegir dirección, vuelve a crecer al maximizar por escala y es mayor en el subconjunto admitido. No hay un incremento distinguible al imponer la ocupación. En el libro final, 79,53 de los 79,94 USD corresponden a la valoración bruta y 0,41 al error en costes. El diagnóstico localiza el fallo de valoración condicional; no prueba que una capa de la red lo cause ni que suprimir un filtro mejore la cuenta. No se ajustó ni promovió una regla.

**Verificación.** Para cada apertura se compararon instante, salida, lado, escala, puntuación y neto con 499. Los ocho archivos del replay 499 resultaron idénticos byte a byte a los publicados. Los intervalos usan 5.000 remuestreos de bloques semanales dentro del año, manteniendo las etapas juntas y recalculando sus denominadores. No cubren variación por reentrenamiento o por régimen futuro.

[Etapas](stages.csv), [por año](annual.csv), [mismos 537 instantes](same_537.csv), [por candidata](candidates.csv), [control de composición](mix_control.csv), [bloques](blocks.csv), [incrementos](increments.csv), [libro y protocolo de referencia](../499_opening_audit/README.md).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m tools.role500_selector_stages \
  "$MODELS477" "$MODELS497" "$HIST397" "$MARKET" "$BUNDLE" \
  docs/work_plan/499_opening_audit docs/work_plan/500_selector_stages
```
