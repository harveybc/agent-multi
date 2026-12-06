# 574-575: integracion de segmentos y cotizaciones USDJPY

Experimento de investigacion, no habilita entrenar agentes ni operar. Solo
FXCM 2018-2020 para ajustar; 2021, interno a TRAIN, para contrastar. Sin
2022+, G10 ni etiquetas entregadas al generador. Mantener la identidad de
los dos productores de 547. No confundir continuidad de precios con horas
fisicamente consecutivas en este archivo incompleto.

| Requisito | Prueba antes de interpretar |
|---|---|
| No aprender puentes a traves de huecos | Separar las rachas horarias antes de confirmar pivotes. Omitir extremos no confirmados. |
| Regimen superior al pivote | Bloques de tres segmentos consecutivos clasificados por volatilidad; aprender transiciones solo dentro de cada racha. Comparar segmento condicionado y donante sin regimen en extremos reales retenidos. |
| Continuidad y control | Resintetizar trayectoria intrasegmento con donante distinto y controles de direccion, duracion y desplazamiento. Medir un rasgo no impuesto: volatilidad realizada. |
| No copiar indicadores ni cotizaciones futuras | Generar dos cintas con semillas fijas, calcular 66 indicadores desde bid OHLC, comprobar prefijo, finitud, deriva marginal y geometria bid/ask. |
| Precio horario y primer minuto coherentes | En los origenes de 539 con H1 valido, medir ambos lados contra los extremos H1, incluyendo en los datos reales. Sin recortar ni rellenar. |
| Sucesor automatico | 575 contrasta, aun si falla 574, el modelo 572 y su distribucion restringida a la vela sobre los mismos origenes reales; reportar falta de soporte y diferencia de energy score pareada por semana. Restriccion solo para simulacion offline. |

Este primer decodificador es empirico, no un VAE. No se presupone que los
tres regimenes expliquen tendencias, que un unico diagnostico caracterice
una distribucion, ni que repetir segmentos aumente la historia independiente.
No producir cuatro anos para entrenamiento a partir de este ensayo.

576: transportar la restriccion de geometria a ambas cintas 574. Usar solo
origenes de 539 con salida real exactamente a +6h y siete horas consecutivas
validas, una cotizacion conjunta admisible en t+1min y apertura bid/ask H1
de salida. Comparar con M1 real en las mismas fechas; informar por separado
el error al sustituir el minuto de salida por el open horario real. El reloj
es retrospectivo y parcial; no simula una cuenta ni selecciona operaciones.

577: fijar 24 semillas y, para cada una, usar el mismo plan de segmentos,
precio inicial, calendario y extremos. Comparar el interior del donante
seleccionado por el plan con su reconstruccion. Medir distancia Wasserstein
del retorno medio-cotizado H6 (movimiento bruto, no neto) al real sobre las
mismas ventanas completas. Las semillas indican sensibilidad del simulador,
no incertidumbre sobre futuros mercados.
