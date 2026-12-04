# 558. Margen prequential sobre semanas liquidadas

Congelar pesos, escalador, candidatos, costes y criterio de 555. Sin nuevo
entrenamiento ni seleccion entre ventanas. Cada lunes ISO UTC fijar un
margen con las 13 semanas calendario anteriores (aproximadamente un
trimestre); nunca usar datos anteriores al inicio del trimestre de arranque
para estimar la utilidad de candidatos. Solo semanas con todas las ordenes
pasivas liquidadas estrictamente antes del corte; una semana sin informes
no aporta evidencia. Si no hay historia utilizable, HOLD, no omitir ordenes.
Mantener el margen de apertura de cada orden. Seleccion por suma USD pareada,
primer cruce estricto por orden, empate al margen mayor, abstencion incluida.

Informar Q4 de arranque y el ano de evaluacion separadamente para cada
modelo; no sumar periodos solapados entre modelos anuales. Controles HOLD y
margen Q4 completo (solo retrospectivo en Q4; conocido en el ano siguiente).
Reconciliar todos los fills y los USD del control con 556. Publicar historia
disponible por fecha, decisiones semanales, numero de cierres y USD vs HOLD.
Comparacion anual sobre los mismos fills con bootstrap pareado por semana
de apertura, estratificado por ano, 10.000 remuestras (semilla 554).
El panel historico ya se uso para investigacion; no es una cuenta prospectiva.
