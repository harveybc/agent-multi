# 561. Atribucion a ejecucion fija de las entradas exclusivas de F

Seleccionar por (ano, barra de entrada) el conjunto F menos B de 560;
confirmar B=H en entradas y reconciliar cantidad y neto anual. Sin
refit ni simulacion de otra politica. Mantener lado, unidades, barreras,
motivo y hora de salida originales. Reconstruir bruto en USD como
lado * unidades * (bid de salida antes de slippage - bid de entrada).
Para barrera SELL convertir ask a bid con el spread de salida; para
calendar, early_value y gaps usar la apertura bid de la barra de salida.

Recalcular spread, slippage de ambas patas, comision de ida y vuelta y
financiacion firmada. Exigir paridad de fills, cuatro costes y PnL por
orden. Desglosar por ano, lado y motivo; informar cuantas ganaban en bruto
y dejaron de ganar en neto. Comparar coste y movimiento en pips ponderados
por unidades (pip EURUSD=0,0001). No interpretar el bruto como trayectoria
operable sin costes: estos tambien influyeron en barreras y oportunidades.
