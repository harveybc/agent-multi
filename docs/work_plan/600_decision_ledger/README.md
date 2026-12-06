# 600. Que decisiones explican fijo menos nativo en la cuenta 2024

599 reproducido para las dos semillas (informe completo identico). 124
discrepancias semilla-tick, no necesariamente 124 fechas distintas. Con 10.000
USD iniciales, ambas rutas de sustitucion reproducen el neto hasta precision
inferior a una millonesima de dolar. No se entreno una nueva estrategia.

| Semilla | Discordancias | Mejoran / empeoran / neutras* | Bruto USD | Coste adicional USD | Neto USD |
|---:|---:|---:|---:|---:|---:|
| 7 | 47 | 14 / 12 / 21 | -39,86 | 73,53 | -113,39 |
| 19 | 77 | 21 / 9 / 47 | +277,09 | 67,50 | +209,59 |

*Sustitucion cronologica, neutro si el efecto neto es inferior a un centavo
en magnitud. En 123/124 el nativo pide NOP y el fijo BUY o SELL. En uno, el
nativo pide SELL y el fijo NOP, sin efecto monetario en la ruta cronologica.
No hay desacuerdos BUY contra SELL. Los cambios estando sin posicion explican
-110,87 de -113,39 USD (7) y +171,21 de +209,59 USD (19); con posicion
abierta, -2,52 y +38,39. Son atribuciones en esta trayectoria, no una tasa de
acierto ni una regla retrospectiva para abrir.

| Semilla / ruta | Orden directa | Posteriores exclusivas fijo | Posteriores exclusivas nativo (restadas) | Otras emparejadas | Total, USD |
|---|---:|---:|---:|---:|---:|
| 7 cronologica | -94,11 | +99,38 | -100,77 | -17,89 | -113,39 |
| 7 inversa | -116,96 | +100,33 | -76,88 | -19,89 | -113,39 |
| 19 cronologica | +187,35 | -209,24 | +231,20 | +0,28 | +209,59 |
| 19 inversa | +48,56 | +26,47 | +133,72 | +0,85 | +209,59 |

Ejemplo (19): el 22-may a las 14:00 UTC, fijo vendio desde plano y nativo
espero. La venta gano +19,11 USD directos, pero el cambio costo -72,27 USD
hasta el fin del periodo. El 6-nov a las 17:00 UTC habia una compra abierta:
cerrarla en lugar de mantenerla redujo su perdida en 3,61 USD, y el efecto
total fue +52,52 USD. Ambos ejemplos usan continuacion nativa comun.
Cambiar el orden invirtio estrictamente el signo en uno y dos ticks por
semilla; maxima diferencia de atribucion individual 80,44 y 101,49 USD.
No contar dos veces las mismas operaciones sumando las dos rutas.

**Decision:** no congelar el critico ni tratar cada discrepancia como un
error. Priorizar una prueba anterior a 2024 de la frontera NOP/entrada,
separando movimiento bruto, coste y oportunidades posteriores; no buscar
umbrales en los casos identificados aqui. Este diagnostico corresponde al SAC
archivado, no al compuesto de especialistas.

[Protocolo y reproduccion](PROTOCOL.md) · [resumen numerico](RESULT.json) ·
[7 cronologico](ledger-7-forward.csv) · [7 inverso](ledger-7-reverse.csv) ·
[19 cronologico](ledger-19-forward.csv) · [19 inverso](ledger-19-reverse.csv).
