# 611. ¿Ayudan las horas en que la cuenta estaba ocupada?

TRAIN histórico 2020–2023 completo; validación secuencial 2024, sin 2025.
Único cambio entre brazos: horas ejecutables de 610 con cuenta nativa
plana (14.708) o todas (19.197). Encoder del actor 7 de 606 congelado;
control de paridad de acciones con cabezal original. X sólo de las
ventanas auténticas (61 canales, 13 observaciones), sin estado ni etiquetas.
Cabezal nuevo 208→8 SiLU→2 para estimar E[ventaja BUY, SELL] en USD.
Escalar ambos objetivos con un mismo RMS de TRAIN plano. MSE, AdamW
3e-4, decaimiento 0,01, batch 128, semillas 7/19/43, 15.000 updates
(100 vueltas equivalentes de 150 updates); permutaciones sin reemplazo
hasta consumir cada conjunto, mismo inicio y presupuesto por pareja.
Sin early stopping, scheduler ni selección por validación para no cambiar
el presupuesto o capturar transitorios. Guardar cabezales a 25/50/75/100.

Con la cuenta plana, máximo entre 0 y las dos ventajas estimadas; empate
o falta de ventaja positiva: esperar. Ocupada, siempre gestor 7. Mismo
motor, costes y cuenta inicial de 10.000 USD. Referencias: actores 7 y
19 con el mismo gestor y 19 completo. Comparación principal: neto final
2024 de todas menos planas para cada semilla, DD y órdenes; por trimestre
en la cuenta continua y sensibilidad al mayor diferencial semanal. No elegir
semilla, checkpoint ni hiperparámetros con el resultado. 2024 ya intervino
en la selección del encoder: validación de desarrollo, no confirmación.
