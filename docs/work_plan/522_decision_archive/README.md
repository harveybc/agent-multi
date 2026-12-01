# 522. Guardar primero la señal; observar la ejecución después

1 de diciembre de 2026. Se corrigió el productor de 518, no la estrategia SELL H6. Ahora calcula por separado los cuatro scores de cada origen con ventana válida y los escribe **antes de abrir el archivo de resultados posteriores**. La opción `--signals-only` termina allí. No construye ni declara señales para ventanas sin entradas válidas.

| Comprobación histórica USDJPY, 2020-H1 a 2023-H1 | Resultado |
|---|---:|
| Orígenes de inferencia distintos de 512 | 7.957 |
| Señales conservadas / esperadas (4 lecturas) | 31.828 / 31.828 |
| Scores antiguos reproducidos / existentes | 19.336 / 19.336 |
| Mayor diferencia absoluta en esos scores | 4,27 × 10⁻¹⁴ o menos |
| Orígenes permitidos por calendario antes de ver la cotización de entrada | 4.998 |
| Sin cotización al minuto de entrada / con entrada | 163 / 4.835 |
| Salida H6 a tiempo / primera cotización posterior (entre los 4.835) | 4.780 / 55 |

**Estructura.** [Señales](signals.csv.gz): un registro por cabeza semestral, lectura y origen, incluso cuando no está permitido operar. [Decisiones](decisions.csv.gz): la misma clave, score, intención y motivo calculados con el calendario conocido y cotizaciones estrictamente anteriores a la decisión. Para comprobar el registro se usa la regla congelada de 521, no se buscan alternativas. Una solicitud no ocupa la posición si falta el bid/ask válido del minuto pactado. Un cierre en el mismo instante de decisión todavía ocupa la ranura, como en 521. La historia del umbral incluye scores anteriores permitidos con cotización de entrada observada; no exige que su resultado haya sido favorable ni conocido.

[Observaciones](quote_observations.csv.gz): una fila por oportunidad de calendario, incluso sin solicitud, con disponibilidad y tiempos de cotización. [Ejecución simulada](simulated_execution.csv.gz): una fila por solicitud, incluyendo las que no tuvieron entrada. Hubo 1.439 solicitudes **sumadas entre cuatro cuentas hipotéticas separadas**: 1.324 con salida puntual, 23 tardías y 92 sin cotización de entrada. No son órdenes de broker, ni se midió P&L. Sellar un archivo de señales en una reconstrucción offline no implica que exista un servicio en vivo.

**Testigo real.** El viernes 2021-07-30 a las 03:00 UTC se recuperaron los cuatro scores que faltaban en la tabla de 518. El encoder no superaba su umbral; las otras tres lecturas tenían posición ocupada. Ninguna pidió vender. Había cotización a las 03:01 y la primera desde la salida H6 se observó a las 09:01: quedó como observación de oportunidad, no como cierre de una orden inexistente. [Cuatro decisiones y evidencia vinculada](witness.csv).

**Reproducir en CPU:** mismo archivo de ventanas, receta, históricos, calendario y entorno que [518](../518_upstream/README.md) y [521](../521_chrono/README.md). El entrenamiento original del encoder no se repite; se reconstruyen las lecturas lineales con los mismos datos anteriores a cada corte.

```bash
python -m tools.role518_upstream SRC509 JOBS509 BUNDLE CACHE511 CLOSURES WORK_PLAN MODELS512 OUT --signals-only
python -m tools.role522_archive WORK_PLAN CACHE511 CLOSURES OUT
python -m pytest -q tests/test_role521_chrono.py tests/test_role522_archive.py
```

Las pruebas truncan el futuro en cada origen, retiran el precio de entrada, retrasan o eliminan el de salida y comprueban que no se borra ni modifica la intención anterior. La falta de precio se registra como tal. Este cambio protege el registro histórico; no modifica el dictamen económico de 521 ni certifica la causalidad de cada productor de características.
