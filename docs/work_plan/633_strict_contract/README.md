# 633. Identidad del entrenador y restauracion con el reloj estricto

Ensayo tecnico no gobernante de S3. Seleccion de reloj por completitud de datos,
sin ajustar arquitectura, rendimientos ni calendario con el monitor. Sin
entrenamiento semanal ni calificacion B0. El control original sigue intacto.

| Requisito | Prueba ejecutada | Resultado |
|---|---|---|
| No consumir mezclas | Antes de crear la red, verificar calendario comun y prefijo, folds, H8 original, reloj estricto, tensor por split, modelo, riesgo y los 36 archivos de etiquetas. Filtrar por decision, origen y madurez en FIT; el monitor no aporta ni gradientes ni medias de payoff. | H4 22004 y H8 46043 ventanas FIT de 13 x 61; 5881 de monitor solo verificadas. Sustituir un archivo real de etiquetas 2023 H3 por el de 629, o el calendario comun por el del prefijo, aborta. |
| Receta efectiva | El cargador de 630/631 pasaba la receta fuente original al constructor aunque los tensores ya usaban la escala de 620. Reconstituir la receta con las constantes efectivas y validar su identidad. No reescalar el tensor. | Fuente b8fa85625fe025a7, efectiva e99f0b5b1def6f54. No se atribuye a esta diferencia un cambio de PnL. |
| Continuidad | Incluir contrato en checkpoint de frontera e intraepoca; comprobar antes de cargar pesos y Adam. Semillas de inicializacion y orden derivadas por digest de version, semilla, lunes, rol y proposito. Misma inicializacion por rol entre H4/H8, checkpoints no intercambiables. | Semilla 7. Cada uno de los 8 ensayos repitio los ultimos cinco lotes en otro proceso de su GPU; igualdad exacta de estado y logits FIT. Falta de contrato o cambio de reloj, semilla o historia rechazados sin ningun paso Adam. |
| Entrenamiento real | Una epoca tecnica completa, lote 512 incluido ultimo parcial, AdamW 3e-4 y decay .001. Testigo de gradiente en los lotes inicial, medio y final. | Los 27 grupos del modelo recibieron gradiente y cambiaron pesos en los ocho ensayos. No se midio convergencia, Sharpe ni retorno. |
| Calendario | Primeros dos lunes del plan para H4 y H8, anos naturales incluyendo bisiestos y testigos de purga en ambos extremos. | [Fechas y duraciones](FOLDS.json). No acredita vintages de mercado, ni paridad semanal en los tres brazos. |

| Rol | Filas H4 / H8 | Actualizaciones H4 / H8 |
|---|---:|---:|
| OPEN_BUY | 69716 / 145988 | 137 / 286 |
| OPEN_SELL | 69716 / 145988 | 137 / 286 |
| CLOSE_BUY | 457177 / 988172 | 893 / 1931 |
| CLOSE_SELL | 436205 / 990528 | 852 / 1935 |

[Recibos y rechazos](ACCEPT.json). Repetir con
`DUAL_HOST=<host-dual> SINGLE_HOST=<host-simple> bash tools/run_role633.sh /var/tmp/role633.<nuevo> /var/tmp/role630.postboot-01 /var/tmp/role632.audit-01`.
El resumen solo se escribe al pasar el cuarteto de ambos brazos y los controles.
El tiempo de FIT no es una estimacion del tiempo semanal con cuentas y registros.

**Siguiente:** conectar la barrera de decision y los libros al mismo contrato
estricto; en el ensayo de dos folds inyectar checkpoint/decision incompatible,
comparar la primera politica de F/W/C y probar el rechazo sin campeon.
Completar los registros D5 por epoca con curvas y contadores; la disponibilidad
historica a la recepcion y los cierres de investigacion siguen diferenciados de
la disponibilidad al cierre de barra. Las semillas 19/43 y los entrenamientos
B0 no se despachan por este recibo.
