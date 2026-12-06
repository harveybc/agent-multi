# USDJPY H6: orden de segmentos y seleccion de donantes

**Decision:** mantener el orden original como control; no exigir que la
ventana economica entera este dentro de una terna de pivotes confirmados
para formar el inventario. No califica datos para SAC.

Ajuste 2018-20; contraste 2021 interno a TRAIN; 24 semillas fijas.
W1 en puntos basicos mide distancia entre distribuciones de movimiento
bruto del precio medio, no retorno de cuenta. Menor es mejor. Soporte
global: las mismas 1.010 ventanas de 577 y sus 24 valores W1 reproducidos.
De ellas 830 tienen seis horas anteriores consecutivas. Para 578, entre
785 y 825 de las 830 entran en celdas hora UTC de semana x tercil de
volatilidad presentes en todos los brazos. El resultado condicionado es
media de W1 por celda ponderada por la frecuencia en el real de 2021.

| 578, brazo | Mediana W1 global | Mediana W1 por hora y volatilidad |
|---|---:|---:|
| Orden original, interior intacto | 3,677 | 12,702 |
| Permutar ternas, conservar signo | 4,374 | 13,087 |
| Permutar segmentos, conservar signo | 4,646 | 13,688 |
| Ventanas reales 2018-20, muestreadas por hora | 4,393 | 11,347 |

Estado de las hipotesis:

1. **Orden**: cambiarlo no arregla el error agregado. Cada permutacion
   mejora solo 7/24 veces en global. Por hora y volatilidad las ventanas
   reales superan al orden original en 23/24. No implica que la hora sea
   por si misma la causa.
2. **Seleccion**: en 579, restringir las ventanas reales de H6 a una terna
   confirmada deja 684 de 1.891 donantes (con historia previa completa).
   W1 global sube de 4,393 a 5,506; mejora en solo 1/24. No son 684 casos
   independientes ni una estimacion de operaciones perdidas.
3. **Misma cantidad y hora**: en 580 el control conserva 684 donantes
   reales sin reemplazo, con identico conteo por hora. W1 global 3,849
   contra 5,506 del filtro; este empeora en 21/24, delta pareado mediano
   +1,588 pb. Dentro de hora y volatilidad, delta -0,050 pb, empeora
   11/24: no hay desventaja condicional consistente a igualdad de tamano.
4. **Placebo horario**: en 581 reasignar las ventanas entre horas conservando
   el tercil y la disponibilidad del pasado no cambia el W1 global. Delta
   por hora/volatilidad +0,094 pb, empeora 13/24. No justifica imponer
   una regla horaria a partir de este panel.

**Limites:** bloques reales son ventanas contiguas individuales, no una
cuenta anual reconstruida. Los controles reales necesitan pasado completo;
el contraste entre ordenes sinteticos utiliza exactamente el mismo inventario
y reloj. Los deltas son pareados por semilla, no diferencias de medianas
ni intervalos de confianza del mercado. Los pivotes son retrospectivos.

**Particion completa ([582](582.json))**: de 1.891 donantes, 684 interiores
(movimiento absoluto medio 15,74 pb), 171 entre ternas completas (21,31 pb),
278 parcialmente cubiertos (14,65 pb) y 758 totalmente fuera (11,62 pb).
De las 1.207 omisiones, 1.036 no se recuperan solo permitiendo cruzar de
terna a terna. No se imputaron retornos. La falta de cobertura no significa
que esas ventanas carezcan de pivotes: no pertenecen a ternas completas.

**Siguiente intervencion:** incluir bloques horarios reales para las ventanas
sin cobertura de ternas, manteniendo la frecuencia observada de cada clase;
contrastar la mezcla contra el generador original y el control integramente
real, sin usar etiquetas del periodo de contraste para decidir que generar.
Sin promover politica ni usar test.

[Protocolo](PROTOCOL.md). Evidencia por semilla: [578](578.json),
[579](579.json), [580](580.json), [581](581.json). Para reproducir:
`tools.role578_sequence order|selection DEST` y
`tools.role580_sequence_controls inventory|clock DEST` como modulos Python.
Pruebas de estructura, soporte, temporalidad y placebos:
`tests/test_role578_sequence.py`.
