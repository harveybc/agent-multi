# 521. ¿Sobrevive el ranking de ventas al decidir en tiempo real?

**No con esta regla de apertura.** En USDJPY H6, PCA208 supera el spread en el ranking retrospectivo de 520, pero en el replay cronológico con margen pierde 0,83 pb por venta tras comisión. No promover, no cambiar umbral ni horizonte para rescatar el resultado. Esto no evalúa otros activos ni demuestra un fallo de convergencia del entrenamiento.

**Primario original: no puntuable íntegramente.** La auditoría empezó desde los orígenes de entrada de 512, no desde el libro liquidado. De 4.835 instantes ejecutables por calendario y quote de entrada, 518 guardó 4.834 en cada brazo. Para el origen del viernes 2021-07-30 03:00 UTC, la salida H6 estaba prevista a las 09:00, justo en el corte semanal permitido. La primera cotización llegó a las 09:01; el filtro de 513 usaba esa hora futura para decidir si archivar el ejemplo. No etiquetamos ese tick como NOP ni le imputamos un score. [Diferencia exacta](mismatch_original.csv). Es un fallo de selección de orígenes, no evidencia de fuga dentro del encoder.

**Contraste separado, fijado antes de medir retornos:** una hora de resguardo al corte, no un filtro sobre el retraso observado. Cobertura exacta de 4.411 instantes por brazo; 3.766 con tres scores previos de la misma hora semanal y cabeza. Las decisiones comparan solo con esos tres; una orden ocupa la cuenta hasta su salida efectiva inclusive. Las órdenes no se solapan, se ejecutan al minuto siguiente y no atraviesan el rollover en la muestra. Siete semestres históricos, 2020-H1 a 2023-H1. No es una confirmación sobre un período nuevo.

| Brazo | Señales / ventas | Acierto neto | Bruto | Tras spread y conversión | Neto Core (IC 95 %) | Neto con 4 pb | Semestres netos positivos |
|---|---:|---:|---:|---:|---:|---:|---:|
| PCA208 | 955 / 310 | 45,2 % | +0,58 | −0,03 | −0,83 [−3,11; +1,43] | −4,03 | 2/7 |
| Ventana completa | 969 / 311 | 45,3 % | +1,29 | +0,66 | −0,14 [−2,84; +2,69] | −3,34 | 3/7 |
| Encoder | 1.006 / 349 | 46,7 % | +0,30 | −0,23 | −1,03 [−3,71; +1,54] | −4,23 | 2/7 |

Medias en pb por venta sobre nominal constante. Spread histórico indicativo FXCM y escenario de comisión Core 0,80 pb por operación completa, sin slippage adicional, no cargos observados de la demo. Los 256 relojes aleatorios obtuvieron en suma una mediana de −273,04 pb y percentil 95 de +468,39 pb. PCA208 sumó −258,04 pb, la ventana −44,36 pb y el encoder −359,62 pb; ninguno supera al control de quedarse fuera (cero). Son sumas por nominal fijo, no rendimiento compuesto del balance. Intervalos descriptivos por bloques de cuatro semanas dentro de cada semestre.

**Reproducción.** [Protocolo original y adenda](PROTOCOL.md) en commits c0605b66 y f4438a7a. Ejecutar `python -m tools.role521_chrono docs/work_plan CACHE511 CLOSURES OUT` (sin margen: salida no cero deliberada y CSV de cobertura); repetir con `--guarded` para el replay presentado. SHA-256 del calendario: `71078e8f9a95c4438405a9fa3dafdffdc0f44183bbf27ba828168c18065e8350`. Se verifican hashes de cotizaciones y P&L de referencia por origen. Pruebas: `python -m pytest -q tests/test_role521_chrono.py`.

[Resumen](summary.csv) · [por semestre](semesters.csv) · [libro por orden](ledger.csv.gz) · [relojes y actividad](clocks.csv) · [cobertura con margen](coverage_guarded.csv).
