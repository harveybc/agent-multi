# 547. USDJPY: el cambio de nivel existe antes de la escala y a la hora verificada

[Protocolo](PROTOCOL.md), commit `3f1960de`. Réplica CPU desde el parquet OHLC
sellado de 508, orden de columnas de la receta 7/66, sin consultar objetivos
ni puntuar precios posteriores a 2022. No se modificó el encoder ni el lago.

**Precio y normalización.** Número de ventanas 2022 que cruzan un extremo
2018–21 en al menos uno de los 13 slots correspondientes, sobre 1.404:

| Serie | Antes de z | En el tensor |
|---|---:|---:|
| Cierre (no es columna directa) | 1.275 | no aplica |
| SMA / EMA de 200 (cada una) | 1.375 | 1.347 |
| Residuo EMD | 1.352 | 1.346 |
| Fracdiff d=0,4 | 1.128 | 1.075 |
| Cierre / SMA200 menos uno | 80 | 91 |
| Retorno de un paso | 46 | 61 |

En los slots usados, el precio original abarcó 102,634–115,477 yenes por dólar
en TRAIN y 113,655–150,233 en 2022. El productor **no hace una EMD adaptativa**:
su residuo es la media móvil causal de 128 cierres. La diferenciación fraccionaria
d=0,4 trunca a 256 coeficientes que suman 0,0731524, no cero: conserva parte
de un desplazamiento constante de nivel. Los cierres fuente eran finitos; no
hubo huecos NaN que interpolar en ese cálculo. Son mecanismos concretos por
los que tres familias pueden expresar un mismo cambio; no prueban que expliquen
por sí solas la pérdida económica.

**Reloj independiente.** Cuerpos G10 contra cuerpos bid FXCM en las mismas
filas, por hora física de apertura de la vela que acaba de cerrar, no por
precio absoluto ni contra los objetivos. La decisión usa el cierre UTC tras
la corrección nominal de 508. Los 13 slots verifican offsets de −24 a 0 h.

| Año | Coincidencias / orígenes | r una hora antes | r correcta | r una hora después | Mediana diferencia absoluta de cierre, JPY |
|---|---:|---:|---:|---:|---:|
| 2021 | 1.420 / 1.420 | +0,0024 | 0,9913 | +0,0257 | 0,001 |
| 2022 | 1.404 / 1.404 | −0,0367 | 0,9980 | +0,0245 | 0,002 |

**Ruta de datos.** Indicadores sobre las barras históricas, máscara de sesión
de entrenamiento, z por columna con media y desviación poblacional de filas
de sesión **anteriores** (mínimo 2.000 valores finitos), luego ventana.
La escala 0/1 de la receta exportada es identidad: no equivale a que el
encoder recibiera precios crudos ni a renormalizar dos veces. Otro cálculo
con estadísticas desplazadas obtuvo diferencia máxima 4,77e−7 (umbral 1e−5).
Truncar la fuente al terminar 2021 no cambió sus 1.218.360 valores de ventana
reconstruidos. Es un control de prefijo concreto, no una certificación
general de causalidad.

**Reproducibilidad.** Con pandas 2.2.2 / NumPy 1.26.4 hubo cero diferencias en
6.009.432 valores (7.004 ventanas × 13 × 66; slots solapados, no ejemplos
independientes). Con pandas 3.0.3 / NumPy 2.5.1, el primer replay **falló**
el criterio exacto: 2.133 diferencias, máxima 1,91e−6. Los hashes por columna
sitúan la primera divergencia antes del z: banda de Bollinger superior (523),
posición relativa en las bandas (482) y ancho (1.128; recuentos de valores de
ventana distintos, no de barras únicas). Ninguna de las 66 cambió su recuento
de ventanas fuera de rango. Las bibliotecas cambiaron juntas: no se atribuye
el efecto a una versión aislada. Fijar el entorno exacto para regeneración.

**Decisión:** no corregir el reloj ni sustituir la escala para arreglar 546.
Siguiente contraste: comparar la representación actual con una relativa
causal de las columnas sensibles al nivel, empezando por una pareja de
controles con idénticas fechas, ejemplos, arquitectura e inicialización,
ajustando los pesos que reciben las unidades nuevas exclusivamente en TRAIN.
Mantener las constantes por lado como referencia y publicar MAE además del
desplazamiento. Menos salidas de rango no bastan para promover el modelo.

[Recibo exacto](result.json) · [por columna](feature_replay.csv) ·
[reloj](clock.csv) · [recibo que falla en el otro entorno](pandas3/result.json).
Reproducción desde la raíz, con los artefactos 508 originales y su caché bid:

```bash
OPENBLAS_NUM_THREADS=1 python -m tools.role547_price_clock_scale \
  --lake "$LAKE" --builder "$OPTION3_BUILDER" --cache "$FXCM_CACHE" --out "$OUTPUT"
python -m pytest -q tests/test_role547_price_clock_scale.py
```
