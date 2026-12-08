# 614. Mezcla de oportunidades frente a cambio dentro de celda

Mismo panel estándar, costes, actores y aperturas adicionales de 613;
resultado principal: neto de la primera orden (no retorno semanal ni de
cuenta). Sin entrenar ni evaluar 2025. Reconstruir las medias de 613 antes
de filtrar. Volatilidad causal de 603: RMS de los últimos 24 retornos H1
observados entre barras consecutivas, hasta la barra ya cerrada.

Separar por cabezal y lado. Fijar cuartiles marginales de puntaje elegido
y volatilidad entre las aperturas de TRAIN; aplicar las mismas fronteras
a 2024. Excluir valores no finitos o fuera de los extremos TRAIN, sin
recortarlos al borde. Soporte mínimo por celda: 10 horas y 5 semanas FX
distintas en **cada** período. Informar cobertura de ambos períodos y
resultado de lo excluido. Sensibilidad con terciles y quintiles, mismas
reglas. Sin seleccionar la partición por los resultados.

En el soporte común, por cabezal, sean p,q las frecuencias de TRAIN y
2024, y a,b los netos medios de cada celda. Cambio V−T = cambio de mezcla
Σ(q−p)(a+b)/2 más cambio interno Σ(p+q)(b−a)/2. Publicar también Σqa,
el contrafactual de conservar los resultados TRAIN con las frecuencias
de 2024. Reconciliar ambos términos, luego promediar los seis cabezales
por igual. No son réplicas independientes ni esta identidad identifica
una causa de mercado o excluye sobreajuste en TRAIN.
