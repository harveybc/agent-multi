# 498. Auditoría de la pausa prospectiva EURUSD 2025

28 de noviembre de 2026. Responde a la [solicitud 497](../497_forward_pause/AUDIT_REQUEST.md)
sobre `f75904d8`, bajo [las reglas congeladas de 496](../496_prospective_pause/PROTOCOL.md).
Auditoría interna cruzada con un revisor Codex separado, no dictamen de Satoshi
o de un tercero externo. Sin entrenamiento, selección de semillas, nuevos
umbrales ni modificación de los servicios.

| Pregunta | Dictamen | Evidencia |
|---|---|---|
| ¿Se reproducen ejecución y contabilidad? | Sí, con las convenciones del simulador. | Desde barras bid y predicciones: 105 operaciones disponible, 104 señal. Entradas y salidas idénticas; desviación máxima de saldo USD 4,92 × 10⁻¹¹ o menor. |
| ¿Se cumple el criterio predeclarado? | Sí, es una regla relativa para remitir a auditoría, no para promover el modelo. | Señal −25,64 % vs disponible y P95 aleatorio −26,29 %. DD realizado 32,91 % vs 33,49 % de ambos controles. |
| ¿Está demostrada una ventaja económica de elegir cuándo pausar? | **No. Cerrar la hipótesis para promoción.** | Pérdida neta USD 2.564,36; solo dos pausas; las 1.024 trayectorias de control fueron la misma cuenta disponible. |

**Por qué el control no identifica la ventaja.** A las 05:00 UTC del 6 de
febrero y las 04:00 del 22 de agosto, la franja 00–06 UTC tenía cero
oportunidades denegadas con la cuenta libre y cero pausas en su historial
maduro. Es un denominador sin observaciones, no una frecuencia cero estimada
sobre muchos ejemplos. El protocolo asignaba probabilidad cero en ese caso.
Hasta su primera pausa, el control tiene la misma ocupación que disponible;
en los únicos dos instantes que la habrían permitido, esa primera pausa era
imposible. Aumentar las semillas no añade información. Hubo 28 combinaciones
semana/franja con probabilidad positiva, ninguna accionable en esa cuenta.
Las duraciones efectivas de la señal fueron 20 h y 5 h (la segunda acotada
desde 9 h por el cierre obligatorio).

**De dónde vienen los USD 65,05.** Diferencia señal menos disponible, sobre
USD 10.000 iniciales. La primera pausa del 6 de febrero desplazó una operación
ganadora (−10,6421 USD) y dejó una entrada exclusiva el día 7 (+28,3866).
La segunda desplazó una perdedora en agosto (+59,3102). Las 103 operaciones
comunes aportaron −12,0092 por el cambio de tamaño con el saldo. Suma sin
redondear: +65,0454 USD; no es interés por estar en efectivo.

**Cómo se comprobó.**

- Un revisor separado reconstruyó el historial de los 13 bloques anteriores
  con oportunidades, la ocupación, la frecuencia por franja y el azar con
  lógica propia, partiendo del panel sellado de oportunidades. Coincidieron
  los libros, ambos intervalos de espera y las 1.026 cuentas; [evidencia
  por franja](pause.json) y [verificador](../../../tools/audit498_pause.py).
- Por otra vía se reconstruyeron el selector ridge, seis candidatas por
  origen, ATR, barreras SL/TP, costes, swap, plazo de liquidación y saldos
  desde barras y predicciones, sin llamar al motor de ejecución ni al replay
  496/497. Se comprobó primero la paridad de las 3.516 oportunidades de 2023.
  Ver [fills y atribución](fills.json) y [código](../../../tools/audit498_fills.py).
- Se verificaron hashes de barras, calendario, receta, arquitectura, lotes,
  auditorías de productores, entrenador, protocolo, campeones y predicciones
  contra sus recibos. Las etiquetas usadas maduraron antes de cada corte; no
  hay etiquetas estacionales de 2025 en el lote ciego. Esto no constituye
  auditoría independiente de todos los productores desde sus fuentes externas.
- Se recalcularon las sesiones por hora local de Nueva York y excepciones de
  los [avisos regionales FXCM de 2024](https://www.fxcm.com/il/client-notifications/19-12-24/)
  y [2025](https://www.fxcm.com/il/client-notifications/18-12-25/). De las 13.176
  horas, dos difieren como horas brutas de apertura; cero cambian admisión
  o plazo de las decisiones. No se verifican fills reales, DD intrabar ni
  recepción histórica en la terminal.
- Se recargaron los cuatro campeones en CPU, modo inferencia: 85.672 valores.
  El largo auxiliar de 2024 tuvo 193/10.560 valores fuera de la tolerancia
  inicial (`atol=1e-7, rtol=1e-5`); máximo absoluto 2,013 × 10⁻⁷. Los
  otros tres pasaron esa tolerancia. Al recalcular los selectores con dichas
  predicciones no cambió ninguna dirección, horizonte o admisión en 3.627
  orígenes de 2024 y 3.642 de 2025. Es paridad de decisiones observadas,
  no identidad de bits ni garantía sobre datos futuros. [Mediciones](inference.json).

**Decisión operativa.** No pasar a demo, no usar este resultado para
reabrir el floating y no recalibrar la regla en 2025. Para una hipótesis
nueva, el primer diagnóstico útil es separar antes de 2025 la calidad de
las aperturas y su coste: la cuenta perdió más del 25 % con y sin las dos
pausas. Un futuro contraste de pausas necesita, además, oportunidades
distintas donde tanto actuar como abstenerse tengan probabilidad positiva.

**Reproducción** (rutas privadas sustituibles por las del inventario):

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
PYTHONPATH="$SAC_RUNTIME" "$TORCH_PYTHON" tools/audit498_inference.py "$MODELS497" "$BUNDLE" "$CPU_PREDS" "$OUT/inference.json"
python tools/audit498_fills.py "$MODELS497" "$MODELS477" "$PANELS496" "$MARKET" "$BUNDLE" docs/work_plan/497_forward_pause "$OUT" --cpu-root "$CPU_PREDS"
python -B -m tools.audit498_pause
```
