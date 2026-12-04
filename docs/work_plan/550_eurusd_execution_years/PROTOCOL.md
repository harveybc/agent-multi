# 550. ¿Se repite antes de 2024 la brecha de ejecución de 549?

Repetir los 32 perfiles de 549 en cada año 2020–23. Una cuenta de USD 10.000
por año, ocho pronósticos cronológicos EURUSD de 477; usar solo orígenes del
año que caben en la serie de barras, nunca disponibilidad del objetivo.
Mismos parámetros cost-paid de 467, regla sl_only, una posición y sizing.
No son los mismos pesos que 2024: se conserva política, no se finge tener
cinco ventanas independientes de un único modelo. Los años previos solapan
desarrollo de la política. Sin calibrar, filtrar lados, entrenar ni usar 2024
para ajustar. Ninguna orden externa.

Condiciones: verificar huellas de predicciones y de la receta/velas/política.
Perfil completo: reproducir los cuatro controles original de 505 en n, compras,
aciertos, early_sl, orígenes, retorno y DD (tolerancia absoluta 1e-8).
Sin fricciones: contrastar con la vía nativa costs=None en todos los campos
del libro. Guardar libros extremos, cuentas por máscara, descomposición por
lado y contribuciones Shapley exactas en pp, con verificación de suma anual.
Primario: signo de retornos sin fricción y completos por año, brecha y factor
de mayor deterioro; cuántos años pierden ya sin fricción y en cuántos cambia
el signo con ejecución. Secundario: contribuciones de cada factor por año,
ganadores, neto BUY/SELL y efecto de quitar solo comisión. No sumar retornos
anuales, ni interpretar el escenario sin fricción como bruto del libro pagado.
