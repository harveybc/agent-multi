# 548. Refit económico pareado: niveles vs unidades relativas

Un par diagnóstico, semilla 7; no una inferencia sobre nuevas semillas.
Mismas 66 entradas, 13 slots y fechas de 539 (5600 TRAIN 2018–21; 1404
monitor 2022). Sin 2023, selección de columnas, simulación ni reajuste de
umbrales. Reproducir el control desde OHLC con el entorno exacto de 547.
Usar todos los cierres H1 del archivo fuente para calcular indicadores
antes de aplicar la máscara. En 10 SMA/EMA (10,20,50,100,200), 3 niveles
Bollinger y residuo EMD usar F(t)/close(t-1)-1. En 3 fracdiff usar
F(t)/close(t-1)-suma(coeficientes del filtro). Denominador: última barra
anterior de la fuente, no la anterior ventana de decisión. Aplicar después
el mismo z expansivo exclusivamente previo. Las otras 49 idénticas; el
tramo 2021 reconstruido sin 2022 debe ser idéntico. Registrar rango de cada
entrada por slot vs TRAIN, no usarlo para escoger la fórmula.

Dos refits end-to-end con el mismo encoder 532/7 (no congelado), cabeza afín
208→2 inicializada a cero en objetivos normalizados, mismos pesos iniciales,
orden de lotes, etiquetas BUY/SELL netas, pérdida L1 media y optimizador.
Semilla 7, AdamW LR 3e-4, decay .004, lote 256, hasta 2000 épocas. Monitor
2022: mínimo de MAE normalizado medio, mejora >1e-8, paciencia 80 desde
época 100, ReduceLR /5 con paciencia 20 desde época 20 y piso 4.8e-7;
restaurar campeón y momentos en cada reducción y campeón al evaluar. Sin
gradientes de validación; es monitor de selección, no test independiente.
Comparar en 2022 MAE por lado vs refit original y mediana TRAIN, y publicar
también la cabeza lineal 544 sin refit (referencia histórica). Registrar
TRAIN, curvas, restauraciones, hashes, pesos y pronósticos por fecha.
Solo recomendar confirmación si ambos lados mejoran sobre el refit y la
mediana y los cuatro extremos superiores de IC semanales pareados al 95 %
son negativos (10000 remuestreos, semilla 548). No inferir P&L del MAE.
