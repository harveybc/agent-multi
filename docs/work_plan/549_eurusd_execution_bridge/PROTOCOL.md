# 549. Descomponer la brecha de ejecución en la cuenta EURUSD de 467

Diagnóstico retrospectivo, no selección de estrategia ni revalidación de
2024. Mantener el campeón de costes de 464, ocho predicciones aprendidas
por origen de 467, los 3.627 orígenes, calendario, capital inicial de 10.000
USD, volumen, una posición, SL/TP y early close sl_only. Primario: encoder
afinado; repetir por separado para el congelado como control de sensibilidad.
No usar pronósticos ideales como entradas, entrenar ni tocar coeficientes.

Factorial completo 2^5: horario de spread; deslizamiento de mercado y stop;
comisión en ambas patas; swap de ambos lados; penetración requerida para TP.
Cada factor vale cero o el valor del perfil de 467. Reejecutar el motor desde
saldo inicial por combinación. Validar los cuatro extremos (dos encoders por
libro completo 0/31) fila por fila, tolerancia absoluta 1e-8. Datos sintéticos
no sustituyen ninguna observación. Fallo en un extremo invalida su atribución.

Medida primaria: contribución Shapley exacta de cada factor a retorno anual en
puntos porcentuales (todos los órdenes, no solo uno). Publicar también neto USD
por BUY y SELL, DD horario, conteos, aciertos y razón de salida por combinación,
rango de efectos marginales por factor, y resultado con los demás activos al
quitarlo por separado. Verificar que las cinco contribuciones suman el delta
real y que BUY+SELL lo reconcilian. La penetración no es una tarifa. Un
efecto incluye cambios de llenado, barreras, ocupación, capital y secuencia.
No identificar la atribución con sumas de facturas, inferencia causal en el
broker, propuesta de eliminar fricciones, ni 32 mercados independientes.
