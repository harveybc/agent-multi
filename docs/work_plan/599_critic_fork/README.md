# 599. Critico fijo frente a actualizacion nativa desde dos campeones

**No adoptar la congelacion del critico.** Reduce los cambios de decision en
ambas semillas, pero no mejora consistentemente el retorno. Esta prueba
interviene sobre las actualizaciones; no vuelve a entrenar desde cero.

| Semilla | Retorno 2024 inicial | Nativo a 128 | Fijo a 128 | Fijo menos nativo | Cambios de accion nativo / fijo | Trades inicial / nativo / fijo |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | +14,28 % | +14,92 % | +13,79 % | -1,13 pp | 57 / 18 | 204 / 186 / 204 |
| 19 | +0,83 % | -3,24 % | -1,15 % | +2,10 pp | 122 / 45 | 297 / 272 / 289 |

Los cambios se cuentan respecto del campeon sobre las mismas 6.207 decisiones
de mercado. Entre los dos brazos hubo 47 y 77 decisiones distintas. El
retorno de cuenta permite que cambien las posiciones posteriores a cada
divergencia; no es atribuible a cada tick individual por division.
En TRAIN al paso 128, nativo/fijo: +0,87/+7,84 % (7), +63,05/+54,57 % (19).

TRAIN 2020-2023, 24.025 transiciones por semilla; 11.939 y 11.897 transiciones
distintas muestreadas. Misma secuencia de lotes dentro de cada par; 128
actualizaciones de 128 ejemplos, LR 0,00003, AdamW heredado. En ambos brazos
se reprodujeron los extremos iniciales de 597 y el primer paso tuvo las
mismas perdidas y decisiones. La distancia de pesos de los criticos y el
error de Q en la sonda fueron cero en todos los controles fijos. En los
nativos, L2 final (Q y Q objetivo): 0,03681 y 0,04728.

Incluso con Q fijo el actor cambio decisiones y termino por debajo de ambos
campeones. Con Q movil el movimiento no siempre fue perjudicial. Esto descarta
que sea necesario que cambie el critico para observar deterioro **en esta
prueba**; no identifica por si solo la causa de toda la trayectoria original.
No promover modelos, reabrir el agente monolitico ni extrapolar al compuesto.
Siguiente diagnostico de bajo coste: sobre los ticks discordantes, comparar
las acciones propuestas desde el mismo estado de cuenta, con costes y una
politica posterior comun. Separar coste directo, operaciones perdidas y
ganancia por reentrada antes de intentar estabilizar mas los pesos.

[Protocolo y reproduccion](PROTOCOL.md), [semilla 7](seed-7.json),
[semilla 19](seed-19.json), [resultado pareado](RESULT.json).
