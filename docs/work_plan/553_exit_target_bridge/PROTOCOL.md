# 553. Puente entre cuatro señales de salida

Fijar órdenes, turnos, barreras, costes y pronósticos de 550-552. No entrenar,
optimizar, ni usar un futuro como entrada de la estrategia. Pregunta:
en qué posiciones habría disparado al menos una vez cada representación
en los mismos turnos observados, antes o en el cierre efectivo.

Comparar (P) delta estacional pronosticado, (S) mismo delta observado,
(C) cierre futuro ejecutable (bid BUY, ask SELL) y (I) primer toque
intrabar ejecutable de SL/TP con calendario, gaps y regla dual del motor.
En P,S,C conservar la regla de primer horizonte que cruza una barrera.
No confundir tocar el SL alguna vez con tocarlo antes que el TP.

Soporte primario: informes con ocho horizontes horarios continuos y
observables en el año. Informar exclusiones contra 552. Control de duración
en los mismos informes: conservar sólo horizontes que terminan hasta la
vela de salida pasiva inclusive (el cierre de esa vela no necesariamente
precede al fill). Comparar sobre destinos SL, TP y calendario y aislar los
785 SL sin disparo y los 17 TP interrumpidos. Publicar desacuerdos en
ambos sentidos; no interpretar contrastes entre oráculos como PnL causal.
