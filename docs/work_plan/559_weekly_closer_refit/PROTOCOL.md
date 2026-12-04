# 559. Actualizar el cerrador sin cambiar su margen

Diagnostico de 555, separado de la recalibracion cerrada en 558. Principal:
Ridge de estado; secundario: estado mas estacional. Comparar pesos originales
contra refit semanal con identico Ridge (alpha=1, SVD), entradas, escalador,
etiqueta en R y margen anual archivado. Sin reentrenar predictor. Misma
muestra inicial; no incorporar el Q4 reservado a seleccionar el margen.
Cada lunes ISO UTC, ajustar sobre el fit original mas todos los turnos del
ano en curso de ordenes cuyo desenlace pasivo ya se conoce estrictamente
antes del lunes. Sin olvido ni recorte del fit. Con cero incorporaciones
exigir paridad con los coeficientes originales. Cada orden usa la version
de la semana de apertura; contar solo primer cruce estricto y ninguna
reinversion. Mantener las aperturas sin turno. Sin ajustes usando el ano
evaluado aparte de la regla prequential declarada.

Evaluar 2021-23: USD frente a HOLD y pesos congelados, numero de cierres,
cambios de accion o momento, RMSE por turno y dispersion de las diferencias
por semanas emparejadas con el mismo bootstrap de 558. Reconciliar decisiones
y USD del congelado contra 556. Archivar las versiones de pesos y cortes.
