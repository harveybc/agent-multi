# 621. H4: futuro, restauracion y coste de una epoca

Testigos de infraestructura CPU para [618](../618_weekly_qualification/README.md)
con los datos [620](../620_h4_inputs/README.md). **No es B0**, no se eligieron
pesos, no se usaron datos de 2025 y no se despacho ningun ajuste semanal.

| Prueba | Resultado y alcance |
|---|---|
| Perturbar desde 2024-07-01 | Cambiar el OHLC futuro, recalcular sigma y alterar la disponibilidad futura del padre cambio 520 ventanas posteriores. Ningun cambio en 27.728 filas previas del reloj ni en IDs, geometria o valores de las 242.307 etiquetas con vencimiento estrictamente anterior al corte, en 4 roles y 4 horizontes. El sufijo debe cambiar por rol/horizonte. [FUTURE](FUTURE.json). |
| Origen de las 562 ventanas | La mascara de finitud de wv.usd.A4 coincide fila a fila con la presencia de 257 cierres positivos y finitos de GBPUSD, AUDUSD, USDCHF y USDJPY en el grid admitido. La interseccion con las 61 columnas y los 13 slots reproduce exactamente los hashes de ambos relojes H4: 24.026 y 6.162 ventanas. Al quitar cotizaciones futuras cambiaron 3.118 ventanas y cero anteriores. [CLOCK](CLOCK.json). Explica la realizacion historica: no sustituye el reloj del padre ni certifica vintages/latencias de recepcion. |
| Reduccion de LR | Con cuatro redes frescas y lotes reales, traza de monitor guionada: campeon activo negativo, pico inactivo y meseta. En el evento 40 restaurar los pesos, buffers y momentos de Adam del evento 1 reprodujo exactamente los logits de referencia. LR 3e-4 a 6e-5. El RNG y reloj siguen adelante; el test de frontera cubre reducciones sucesivas, piso, contador ES y ausencia de campeon. [RESTORE](RESTORE.json). No son 40 epocas entrenadas. |
| Reanudacion local | En cada experto real con momentos AdamW no vacios, proseguir un lote conocido, alterar estado, recargar snapshot y repetirlo con el mismo LR y RNG da el mismo loss, pesos y Adam bit a bit. No prueba persistencia del cursor de datos de un proceso distribuido ni recuperacion tras fallo electrico. |
| Tiempo real | Una pasada completa desde cero de los cuatro expertos; batch 512, ultima fraccion incluida, AdamW, CPU con cuatro trabajadores de dos hilos. 1.305.679 etiquetas solapadas, 2.551 lotes. Inferencia determinista sobre ambas ventanas y arbitraje tick a tick con tablas de conversion ajustadas en FIT. 190,0 s de pared (incluye preparacion y test local de reanudacion), de ellos 1,66 s para cargar el motor y simular ambas cuentas. Leer [EPOCH](EPOCH.json) para tiempos por rol, DD y hashes de equidad y acciones. |

| Cuenta de 10.000 USD | Operaciones | Neto USD | DD maximo |
|---|---:|---:|---:|
| FIT 2020-01-01 a 2024-01-01 | 1.260 | -3.058,35 | 31,11% |
| Monitor 2024-01-01 a 2024-12-30 | 50 | -96,57 | 2,44% |

La actividad del monitor (50/52) es insuficiente para ser campeon. Los retornos
no demuestran convergencia ni comparan recetas: provienen de una epoca destinada
al cronometraje. A velocidad constante de **este** ensayo, 180 epocas son 9,5 h
y 2.000 son 105,6 h por cuarteto en esta CPU. No incluyen el registro completo
de una campana, interrupciones ni costes de despliegue. No son un ETA para GPU.

Reproducir: `bash tools/run_role621.sh <panel619> <datos620> <salida-nueva>`.
La secuencia aborta ante fallos y no encola B0. Siguiente paso: integrar en el
entrenador la restauracion probada, el cursor de lotes, el registro por epoca y
el observador B0; exigir igualdad de acciones y cuenta tras reiniciar el proceso,
resolver la admision de D1 y cronometrar el ejecutor definitivo en el hardware
destinado. No acortar H4 ni conceder convergencia por paciencia agotada.
