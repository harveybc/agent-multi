# 508. Option 3 H6: reloj corregido antes de construir las muestras

**Entregado:** tres NPZ de desarrollo, enero 2016–diciembre 2023, con el mismo inventario ordenado de 114 entradas candidatas en siete familias, ventana de 13 observaciones y stride 2. No son pesos entrenados. No se abrió el año de test para medir desempeño. Ni el lago ni los archivos/procesos del entrenamiento contemporáneo de Retsu fueron modificados.

| Par | Filas admitidas antes del warm-up | Ejemplos H6 válidos | Válidos H2 2023 | Altas / bajas vs v1, por origen físico | Filas excluidas por semana no comprobada |
|---|---:|---:|---:|---:|---:|
| USDCHF | 29.818 | 15.618 | 946 | 1.595 / 1.607 | 52 |
| USDJPY | 29.820 | 15.600 | 946 | 1.595 / 1.607 | 52 |
| NZDUSD | 29.823 | 15.599 | 946 | 1.590 / 1.611 | 51 |

**Cómo se resolvió el reloj.** El timestamp G10 nominal identifica la apertura H1, no su disponibilidad. Para este archivo concreto, en 2016–2018 la corrección observada fue +4 h en verano estadounidense y +5 h en invierno; en 2019–2023 fue +4/+5 según el calendario de Londres. El instante de decisión añade una hora de barra después de convertir la apertura. No aplicar esta tabla fuera del periodo, al EURUSD Option 2 ni a una fuente live sin otra verificación.

1. La primera hipótesis (extender la regla europea de 506) pasó sólo 234 de 288 controles por mes con retornos apertura-a-apertura y un mínimo diario. Se conserva el rechazo en [clock.csv](clock.csv).
2. Las semanas donde ambos calendarios discrepan distinguen las dos hipótesis por **forma de vela**, no por PnL: [24 contrastes año/par](eras.csv). Se usaron cuerpos bid completos de [FXCM](https://github.com/fxcm/MarketData), 09:00–16:59 UTC de lunes a viernes. En las mismas horas se calcularon correlaciones frente a una hora antes y una después. La conversión elegida pasó en [288 meses](months.csv) y [1.248 semanas/par observables](weeks.csv); el mínimo mensual fue 0,98968. Es evidencia retrospectiva del reloj, no una atribución certificada de la causa al proveedor. El nuevo contraste no convierte los fallos individuales del primer control en aprobaciones de calidad de todas las cotizaciones.
3. Control externo: las comunicaciones oficiales de la Fed del [16-03-2016](https://www.federalreserve.gov/newsevents/pressreleases/monetary20160316a.htm) y [20-03-2019](https://www.federalreserve.gov/newsevents/pressreleases/monetary20190320a.htm) salieron a las 14:00 EDT. El minuto USDJPY de máximo rango bid del día en los archivos FXCM M1 (semana 11 de 2016 y 12 de 2019) fue 18:00 UTC en ambos casos. Los hashes de los archivos M1 fueron cecff5208b8aa6285ca66c8f937d8388b698e57bd650b1d2e1d7dc8e8a8d3e1c y 61e22d23b7294f482a0fe5c619678ca24a981fa7fc7fe7c7957bee52fc18a3b5. [Manifiesto H1](references.csv).
4. En la semana terminada el 9 de julio de 2023, la referencia H1 y M1 está vacía. No hay orígenes de esa semana en los NPZ: no participa como fila de sesión en el z ni en la serie STL. No se reemplazó por datos FXCM ni sintéticos. Los indicadores de precio a fechas posteriores sí conservan la historia causal de OHLC G10; excluir una semana de decisiones no borra sus precios previos del mercado.

**Construcción.** Sobre OHLC finito, el productor calcula las siete familias; multitaper e Hilbert incluyen en el refresco el extremo recién cerrado. El estado está anclado al inicio original del archivo, no se reinicia en cada segmento. Sobre hora física se aplica la misma sesión de aprendizaje de Option 3 (martes 09 a viernes 09 UTC); no es el calendario completo de ejecución con festivos/rollover del simulador. En filas de sesión verificadas se calculan z expansivo exclusivamente con historia anterior (mínimo 2.000), ventanas que deben cubrir 24 horas continuas y target estacional H6. `input_ok` no depende de la etiqueta futura; `valid` sí. Se purgan etiquetas que crucen un corte de ajuste, selección o monitor. El STL paralelo se verifica contra el secuencial y se rederivaron desde precios 120 etiquetas de los archivos persistidos.

**Entrega a Retsu.** En el equipo de construcción, el paquete persistente está en `~/.local/share/agent-multi/datasets/option3-clock-v2-508/`, fuera de los checkouts. [Manifiesto con identificadores](bundle.json); [verificación por año](verified.csv). Para clasificar una corrida se necesita el hash del NPZ realmente leído, o su manifiesto de generación si el formato difiere; además del hash de receta/checkpoint, corte, horizonte y métricas por split. Si coincide con `legacy_sha256` es evidencia v1; si coincide con `file_sha256` es v2; sin linaje verificable queda sin clasificar. No atribuir cambios del resultado a la corrección por coincidir los conteos. Las 114 son el pool de **reselección**, no una orden de cambiar la arquitectura del modelo ya entrenado. Este paquete no incluye test: el driver antiguo que exige filas de holdout no debe usarse sin un modo de desarrollo separado.

**Reproducción en CPU** (usar un nuevo directorio de salida; el constructor rechaza sobrescrituras):

```bash
REPORT=docs/work_plan/508_corrected_clock
python -m tools.role508_clock "$LAKE" "$FXCM_CACHE" "$CLOCK_REPORT"
OPENBLAS_NUM_THREADS=1 python -m tools.role508_build "$LAKE" "$OPTION3_BUILDER" "$V1_NPZS" "$CLOCK_REPORT" "$NEW_V2" --workers 12
python -m tools.role508_verify "$LAKE" "$NEW_V2" "$CLOCK_REPORT/verified.csv"
python -m pytest -q tests/test_role508_clock.py tests/test_role508_build.py
```

Decisión: usar v2 para el contraste de reselección/refit, no para habilitar una cartera por el solo hecho de corregir las horas. El arbitraje BUY/SELL/NOP y los presupuestos por activo siguen separados. Falta medir rendimiento de modelos entrenados bajo v2, no reconstruir nuevamente estas ventanas.
