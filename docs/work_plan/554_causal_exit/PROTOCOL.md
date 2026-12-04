# 554. Contraste causal de primer toque (diagnostico, no promocion)

Mismos fills efectivos y unidades de 550/551. Extender los turnos hasta la
salida pasiva, incluso si el cerrador original ya salio. Una sola salida por
posicion; sin reutilizacion. Turnos comunes con pronostico nuevo y sin gap o
calendario prioritarios. Precios de entrada y ejecucion, comision y swap
de 551. Reconciliar contra el libro original hasta el cierre efectivo.

Etiqueta: SL antes que TP o calendario (TP y calendario son negativos).
Logistica L2 C=1, escalado ajustado solo en fit; A: distancias desde la
cotizacion ejecutable de apertura a SL y TP en ATR de la barra anterior,
lado y horas al corte. B: A mas ocho deltas estacionales archivados,
firmados por lado y en ATR. Control: frecuencia de SL en fit.
Medir por turno Brier, log loss, AUC y calibracion por deciles fijos de
probabilidad. No interpretar los turnos correlacionados como replicas.

Evaluar 2021, 2022, 2023. En cada bloque ajustar desde 2020 hasta antes
del 1 de octubre anterior; elegir umbral solo en octubre-diciembre anterior
sin reentrenar. Purga por vida completa de la orden al corte. Umbrales
0.50:0.05:0.95 y no cerrar; maximizar suma de USD incrementales contra HOLD
en primera senal, desempatar por mayor umbral. Publicar tambien umbral fijo
0.50 para separar probabilidad y seleccion de umbral. En evaluacion incluir
todas las aperturas en el denominador, con cero delta si no hay cierre.
Comparar por ano y en pares con HOLD y regla original; no usar 2024.
