# 602. Cruce de origen y continuacion, 2020-2023

Panel primario: union (UTC, lado) de todos los intentos en posicion plana
de las referencias nativas de 601. Incluir rechazados, no seleccionar por
resultado. Origen 7/19 significa que la hora pertenecia al desacuerdo
abrir/NOP de esa semilla; no implica que el actor nativo recomendara abrir.
Conservar pertenencia doble en los grupos, contar una vez en la union.

En cada caso, esperar desde inicio del ano para establecer exactamente el
mismo capital (10.000 USD), posicion plana y cero entradas. Forzar BUY/SELL
o NOP en el tick; desde el siguiente turno seguir las acciones nativas de
la semilla 7 o 19 hasta liquidacion anual. Mismo mercado, costes, perfiles
y calendario en las cuatro ramas. Admisibilidad y condiciones de la apertura
invariantes frente a la continuacion. Control NOP contra NOP y conciliacion
con el libro y saldo de cada rama. No acumular efectos con futuros solapados.

Medida principal: ventaja media de abrir frente a esperar (USD por caso
ejecutable), por origen x continuacion. Reportar union, exclusivos,
interseccion y anos. Separar componentes directos, posteriores y costes. La
diferencia entre filas a continuacion fija describe composicion del panel,
no habilidad causal del selector. La diferencia entre columnas a origen fijo
es pareada. No ajustar parametros ni usar el monitor 2024 para puntuar.
