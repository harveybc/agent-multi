# 639. Arranque multisemilla H4: identidad, no convergencia

**Resultado:** tres inicializaciones independientes verificadas contra la receta corregida, cero épocas nuevas de entrenamiento. [Recibo con los doce contratos](PREFLIGHT.json). H8 no hereda esta comprobación.

Con las ventanas reales de 13 × 61, FIT 2020-2023 (22.004 ventanas) y monitor 2024 hasta el 30 de diciembre excluido (5.881), se reconstruyeron los cuatro expertos y la permutación completa de la primera época por semilla. Se cotejaron las etiquetas, índices, geometrías, horizontes y medias de payoff. En los cuatro roles hay tres huellas distintas de pesos iniciales, tres de permutación y una sola de datos de entrenamiento. Para la semilla 7 coinciden exactamente las huellas de parámetros iniciales, orden, contrato y visitas de la anterior E1. No se puntuó el monitor ni se ejecutó Adam.

| Filas por época prevista | OPEN_BUY | OPEN_SELL | CLOSE_BUY | CLOSE_SELL |
|---|---:|---:|---:|---:|
| Cada semilla | 69.716 | 69.716 | 457.177 | 436.205 |

Son 1.032.814 ejemplos etiquetados por semilla, no otros tantos ticks independientes. Ventanas y costes no cambian entre semillas.

## Aceptación del ejecutor B0 retrospectivo

| Requisito | Testigo / acción ante fallo |
|---|---|
| Misma receta y datos, semillas realmente independientes | 639 verifica las entradas reales y las huellas anteriores. En el ejecutor, rechazar cualquier rol de otra semilla o historia antes de actualizar o puntuar. |
| Trayectoria completa por semilla | Una GPU por cuarteto cuando haya memoria. Inicializar E0 sin pasos ni selector; después de cada pasada completa, barrera de cuatro roles y libros nativos FIT/monitor sobre las mismas ventanas. Un rol ausente no equivale a NOP. |
| Restauración con procedencia | El registro de la época identifica el cuarteto **evaluado** y por separado el siguiente cuarteto **después** de la posible restauración con Adam. Corte eléctrico entre las dos operaciones: reanudar desde el último límite confirmado sin contar dos veces la época ni saltar ejemplos. |
| Parada y comparación | A E179 rechazar parada por paciencia: el contador comienza a incrementarse en E101. A E180 sólo aceptar si el contador real llegó a 80 **y** hay meseta activa. Comprobar el contador contra los eventos del selector, no sólo la edad de la curva. Si no, continuar hasta E2000. Comparar las tres medianas y los tres representantes por separado; 2 pp inclusive, no promedio de semillas. |
| Informe final | Escribir curva, PNG, época representativa y causa también en interrupciones. Un recibo parcial, pico temprano o benchmark de hardware no autoriza ajustes semanales. |

El [comparador de curvas](../../../tools/role639_seed_preflight.py) verifica forma, conjunto de semillas, edad mínima y dispersión; **no** autentica por sí solo el contador ni el origen de cada punto. Los [testigos](../../../tests/test_role639_seed_preflight.py) incluyen meseta activa negativa tras un pico positivo, duplicado, ausencia, inactividad y divergencia en el representante con medianas iguales.

**Bloqueo concreto de despacho:** 638 es un testigo E0/E1 con semilla fija. La continuación técnica 622 limita épocas y admite anclas para casos de prueba concretos. Ninguno es el ejecutor B0. El siguiente entregable es el ejecutor persistente H4 que conecte entrenamiento, barrera de cuenta, selector, recuperación y finalización bajo un solo contrato; cotejar su trayectoria de semilla 7 con E0/E1 de 638 y probar interrupción antes de desplegar procesos largos. No quitar los límites a los testigos ni volver a medir una E1 aislada como resultado científico. H8, refit semanal, DEAP y promoción siguen separados.

Reproducción CPU: `PYTHONPATH=.:tools OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m tools.role639_seed_preflight <datos-633> <candidato-638> <json-nuevo>`. Tres procesos independientes; el script no sobrescribe el recibo.

## Diagnóstico lateral de codificación

[CSV de las 61 columnas](H4_ENCODING_AUDIT.csv). Sin entrenar, sin consultar retornos ni cambiar B0. Para cada columna se ajustaron 15 cortes por cuantiles a los últimos slots de los 22.004 orígenes de FIT. En cada ventana se compararon los dos últimos slots (stride de dos barras observadas), no dos cuantiles adyacentes por construcción ni dos decisiones necesariamente consecutivas. Se conservaron los empates: los niveles vacíos también son evidencia. La columna final cuenta cambios de dos o más bits en Gray reflejado. Un salto de varios niveles aún puede cambiar sólo un bit. Estos porcentajes no son estimaciones de SNR, retraso de fase ni rentabilidad, y cuantizar por separado un seno y un coseno no es una propuesta para representar una fase. El catálogo anterior de fase 1 incluye más columnas y no comparte este denominador.

Reproducción: `PYTHONPATH=.:tools CUDA_VISIBLE_DEVICES='' python -m tools.role640_encoding_audit <candidato-638> <datos-633> <csv-nuevo>`.
