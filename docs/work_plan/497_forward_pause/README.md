# 497. Comparacion de cuenta de 2025 con reglas congeladas

Sigue el [protocolo 496](../496_prospective_pause/PROTOCOL.md). No hay
busqueda de umbrales, de semillas, de duracion ni de costes. El objetivo
es decidir si pausar ante una BUY rechazada identifica mejores momentos
para no operar que permanecer disponible o pausar al azar.

## Resultado sellado

EURUSD 2025, 3.642 decisiones, una ranura, USD 10.000 al inicio, costes
configurados identicos. No se reajusto la estrategia. DD realizado, no
intrabar. Porcentajes de retorno respecto al capital inicial.

| Brazo | Retorno neto | Saldo final USD | DD max. | BUY/SELL | Ganadas/total | Pausas | Horas expuestas |
|---|---:|---:|---:|---:|---:|---:|---:|
| Disponible | -26,29 % | 7.370,60 | 33,49 % | 34/71 | 51/105 | 0 | 3.585 |
| Pausa por BUY rechazada | -25,64 % | 7.435,64 | 32,91 % | 34/70 | 51/104 | 2 | 3.561 |
| Azar, cada una de las 1.024 trayectorias | -26,29 % | 7.370,60 | 33,49 % | 34/71 | 51/105 | 0 | 3.585 |

La mejora relativa fue de USD 65,05 (+0,65 puntos porcentuales) y la
perdida absoluta con la senal fue de USD 2.564,36. Las pausas fueron
el 6 de febrero (05:00-01:00 del dia siguiente, UTC) y el 22 de agosto
(04:00-09:00 UTC). Desplazaron dos entradas del brazo disponible; otra
entrada exclusiva de la senal deja la diferencia en una operacion neta.
Ambos brazos tuvieron cero semanas observadas sin apertura.

**Dictamen mecanico: pasa a auditoria, no a demo.** La regla supera el P95
y cumple los dos limites de DD, pero el placebo es identico a disponible:
en las ultimas 13 semanas observables de 2024 hubo una pausa de referencia;
durante 2025 hubo 28 combinaciones semana/franja con probabilidad positiva,
pero en los unicos dos origenes denegados con la cuenta disponible esa
probabilidad era cero. Ninguna semilla podia producir una pausa inicial
en esos origenes. No es evidencia de superioridad sobre una politica
competidora que realmente haya pausado, ni de rentabilidad. No retocar
el control o la estrategia para repetir la calificacion sobre 2025.

Los cuatro ajustes terminaron por paciencia en 179 epocas. Campeones de
2025 (corto/largo): epocas 15/85; de 2024 (auxiliar): 43/23. Para 2025 se
usaron 11.573/4.153 ejemplos de ajuste y 1.619/588 de monitor, corto/largo.
[Congelacion](freeze.json), [dictamen sin redondear](result.json),
[libros](books.csv), [pausas](pauses.csv), [controles](paths.csv.gz) y
[solicitud independiente](AUDIT_REQUEST.md).

## Calendario

Los avisos regionales de FXCM del
[19-12-2024](https://www.fxcm.com/il/client-notifications/19-12-24/) y
[18-12-2025](https://www.fxcm.com/il/client-notifications/18-12-25/)
enlazan los horarios FX en GMT. El [PDF 2024](https://docs.fxcorporate.com/il/clients-notification/2024/FXCMCFDHolidayHours-Dec2024-il-he.pdf)
indica cierres a las 19:00 y 20:00 los dias 24 y 31, reapertura 06:00;
el archivo de investigacion indica 20:00 y 21:00. El
[PDF 2025](https://docs.fxcorporate.com/il/clients-notification/2025/FXCMCFDHolidayHours-December2025-il-he.pdf)
indica 19:00 en ambos cierres y 07:00 en ambas reaperturas, tal como
consta en el archivo. No se sustituyeron las cotizaciones observadas del
proveedor independiente por cotizaciones de FXCM. No son la misma cosa
que el horario permitido para enviar una orden.

Se reconstruyo el horario semanal en America/New_York con esas cuatro
excepciones y se comparo con las clausuras del archivo en todas las 13.176
horas de julio 2024 a diciembre 2025. En las dos sesiones afectadas de
diciembre de 2024 no cabia ninguna ventana de decision completa: 12 horas
tras reapertura + 24 horas entre primera y ultima observacion, con salida
obligatoria 12 horas antes del cierre. Cero cambios de admision y cero
cambios del plazo de liquidacion para las decisiones permitidas. Esto
verifica el calendario operativo, no la recepcion real por una terminal.

## Entrenamiento

Dos cortes cronologicos con redes independientes para 1-6 h y 24/48 h.
Corte 2025: ajuste enero 2021-junio 2024; monitor julio-diciembre 2024;
2025 solo inferencia, sin etiquetas estacionales. Corte auxiliar 2024:
mismo esquema desplazado un ano hacia atras; el historial de pausas de
2024 proviene de predicciones fuera del ajuste. Los 13 bloques maduros con
origenes de decision son los de la implementacion 496; las sesiones sin
ningun origen admisible no aportan observaciones. Las cuentas anuales
reinician capital, no el historial para el control aleatorio.

61 entradas, 13 observaciones con stride 2, 22 ramas, representacion 208;
sin pesos de redes anteriores. Para cada corte se ajustan de nuevo
escalador, Kalman y GMM. Se purgan etiquetas por su horizonte maximo:
maduran estrictamente antes del corte. AdamW, lote 256, LR inicial 3e-4,
weight decay 0,004; monitor MAE, delta 1e-8; tope 2.000 epocas, paciencia
80 que cuenta desde la epoca 100, ReduceLR /5 con restauracion y paciencia
20 que cuenta desde la epoca 20, piso 4,8e-7. Verificar un paso contra el
archivo antes de abrir 2025: en 2023 las 3.516 oportunidades deben coincidir
campo por campo con 496, incluidos sus plazos, coste neto y resultado.

Artefactos: `freeze.json` conserva hashes y cortes de madurez; `result.json`
conserva el dictamen mecanico; `paths.csv.gz` contiene las 1.026 cuentas,
`books.csv` las operaciones de los dos brazos deterministas y
`pauses.csv` los intervalos de la regla. Codigo de [replay](../../../tools/role497_forward.py).

## Reproduccion

Usar la misma instantanea de productores, `DATA459`, `HISTORY397`, `MARKET`
y `BUNDLE` que en 477. Los dos procesos de preparacion deben ser independientes
porque el productor instala sus propios modulos en la ruta de importacion.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m tools.role477_folds 2024 "$SNAPSHOT" "$BUNDLE/RECIPE.json" "$HISTORY397" "$MARKET" "$DATA459" "$ROOT/2024"
python -m tools.role477_folds 2025 "$SNAPSHOT" "$BUNDLE/RECIPE.json" "$HISTORY397" "$MARKET" "$DATA459" "$ROOT/2025" --blind
for year in 2024 2025; do
    python tools/role477_train.py "$ROOT/$year" "$BUNDLE"
done
python -m tools.role497_forward "$ROOT" "$HISTORY397" "$MARKET" "$BUNDLE" "$ROOT477" "$PANELS496" "$OUT"
```

En la ejecucion distribuida cada GPU encadena los dos cortes de un solo
cabezal con `--task short` o `--task long`. El [recolector](../../../tools/role497_collect.sh)
transfiere los campeones y predicciones antes del replay en CPU. El semestre
de monitor tambien calibra el selector economico; no se presenta su retorno
como confirmacion. Las semillas aleatorias son controles en la misma serie,
no 1.024 mercados independientes.
