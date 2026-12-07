# 601. Abrir o esperar en los desacuerdos pre-2024

Reusar los vectores finales de 599 guardados por 600. Dos semillas (7 y 19),
sin modificar pesos, umbrales ni ventanas. Los actores se ajustaron en
2020-2023 y sus campeones usaron el monitor 2024. Estos resultados son
retrospectivos dentro de TRAIN, no una prueba prospectiva.

Primero reproducir los retornos y conteos de trades de la cuenta continua
TRAIN de 599 con ambos vectores. Luego usar cuatro cuentas anuales de
10.000 USD: la politica nativa como referencia primaria y la fija como
sensibilidad. No contar las dos continuaciones como muestras independientes.
En cada origen donde las dos senales discrepan entre NOP y una direccion
y la referencia esta plana, cambiar solo ese acto. Reproducir el prefijo y
la politica posterior de la referencia hasta liquidacion al final del ano.
Verificar mismo estado inicial y reconciliar en USD bruto menos costes,
neto directo, neto posterior y saldo terminal. Un rechazo se registra aparte.
Los efectos son individuales con futuros solapados: no se suman como retorno.

Publicar todos los casos y medias por semilla, ano y lado. Como particion
descriptiva anterior a los resultados, distinguir direccion alineada u opuesta
al cambio de cierre bid de las seis horas precedentes al acto; marcar aparte
huecos y cambio cero. No estimar umbrales. Medir signos opuestos del neto
directo y de cuenta (tolerancia 0,01 USD), y soporte semanal. No promover.
