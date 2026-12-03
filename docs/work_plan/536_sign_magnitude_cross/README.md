# 536. El signo del modelo completo ayuda; sustituir su magnitud no se confirma

Tareas 1 y 2 del checkpoint 535. USDJPY, cambio del componente estacional a 6 h, 66 entradas. Menor MAE es mejor; no es retorno financiero. El [protocolo](PROTOCOL.md) se fijó en `37c56483` antes de medir las combinaciones. «Fijo» significa encoder congelado con cabeza entrenada; «completo», encoder y cabeza afinados juntos. Se cruzaron pronósticos de la misma fecha y semilla, no pesos. No se reentrenó ni seleccionó ninguna semilla.

| Origen del signo | Origen de la magnitud | MAE ene–jun 2021 | MAE jul–dic 2021 |
|---|---|---:|---:|
| Persistencia (cambio cero) | — | 0,104585 | 0,113347 |
| Fijo | Fijo | 0,100307 | 0,107236 |
| Fijo | Completo | 0,103680 | 0,106954 |
| Completo | Fijo | **0,099512** | 0,106803 |
| Completo | Completo | 0,100478 | **0,106195** |

**Exploración.** 1.084 fechas, 26 semanas UTC, cinco semillas emparejadas. Solo completo/fijo redujo el MAE medio frente a ambas diagonales y persistencia. Diferencia frente a fijo/fijo: −0,000796 (IC semanal 95 % −0,001510 a −0,000127); frente a completo/completo: −0,000966 (−0,005541 a +0,002969).

**Confirmación cronológica.** Inferencia para 1.308 orígenes con entrada disponible; 1.146 puntuables tras exigir etiqueta válida y las seis horas dentro del semestre. 27 semanas UTC. Frente a fijo/fijo, el candidato bajó el MAE en 0,000433 (IC −0,001408 a +0,000290); frente a completo/completo lo **subió** en 0,000608 (−0,004450 a +0,005393). No cumplió el criterio registrado. Las cinco semillas no son cinco historias de mercado independientes.

**Qué explica el cambio.** El signo del completo acertó más en ambos bloques (62,42 % vs 58,49 %; 64,03 % vs 63,00 %). A igual signo completo, la magnitud fija redujo la penalización por equivocarse de dirección en S2 (0,020589 → 0,015294), pero dejó demasiado pequeños los cambios pronosticados: el déficit subió de 0,071253 a 0,086299. La caída del exceso de magnitud no compensó la diferencia. No se justifica sustituir el completo por el híbrido, ni traducir este MAE a rentabilidad.

**Reproducción.** Desde la raíz: `python -m tools.role536_sign_cross` con los artefactos de 532/534 y el dataset identificado en 525. Se verificaron los diez hashes de pesos y la identidad exacta de las dos diagonales de S1 con sus predicciones archivadas. Al repetir la inferencia en CPU, la máxima diferencia frente al cálculo archivado fue 1,90 × 10⁻⁶ o menor. [S1](S1/) y [S2](S2/) contienen MAE por mes y semilla, descomposición y contrastes; [S2/predictions.csv.gz](S2/predictions.csv.gz) permite auditar el cálculo sin ejecutar la red.
