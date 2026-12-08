# 615. Hora frente a lado en aperturas adicionales

Usar sólo las horas ejecutables en ambos sentidos donde 7 esperaría, cuenta
estándar, primer trade neto de costes, panel 610/612, seis cabezales finales
611. Las acciones se calculan antes de puntuar, sin ajustes. Sin 2025.
Por período comparar dentro de año/trimestre, día de la semana, hora UTC
y cuartil de volatilidad causal de 603. Cortes de volatilidad únicamente
en la población elegible de TRAIN, no por resultado. Publicar pérdidas
de cobertura por falta de volatilidad o fuera del rango de TRAIN.

En cada estrato mantener los números exactos de BUY, SELL, NOP. Control
sin puntaje: permutar uniformemente esos comandos entre las horas del
estrato; calcular su esperanza exacta, no elegir una permutación. Control
intermedio: mantener las horas elegidas y permutar sólo los lados entre
ellas con los mismos recuentos. (Intermedio − control) mide selección
de hora con lado neutralizado; (observado − intermedio) mide asignación
de lado a hora dado el horario. Suman exactamente (observado − control).
No son dos efectos causales independientes. Ponderar por órdenes dentro
de cada cabezal; luego igual peso por cabezal. Mantener los estratos sin
libertad para permutar en el total (efecto identificable nulo por diseño);
informar soporte con horas no elegidas y con mezcla de lados.

Adicional: en cada hora seleccionada invertir BUY/SELL sin mover la hora.
Este espejo no conserva la mezcla de lados; no sustituye al control de
arriba. Reportar por trimestre y repetir con terciles y quintiles.
Son contrafactuales locales sin reentrenamiento, no P&L secuencial.
