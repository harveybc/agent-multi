# 549. Qué separa el +27,32 % del −9,24 % en EURUSD

[Protocolo anterior al replay](PROTOCOL.md), `1d690b02`. Dos predictores
(afinado y congelado), cada uno en las 32 combinaciones de ejecución, con las
predicciones aprendidas de 467 en los mismos 3.627 orígenes de 2024. Cuenta
inicial de USD 10.000 por combinación, regla multihorizonte y tamaño sin
cambios. No son 64 mercados; son contrafactuales del mismo año. Los cuatro
libros extremos coinciden con los archivos de 467 en sus 19 columnas,
1.710 operaciones en total, tolerancia absoluta 1e-8.

| Predictor y perfil | Retorno | DD horario | Aciertos | BUY: neto USD | SELL: neto USD |
|---|---:|---:|---:|---:|---:|
| Afinado, sin fricción | +27,32 % | 12,01 % | 160/423 | +1.288,39 | +1.443,96 |
| Afinado, completo | −9,24 % | 23,35 % | 146/415 | −1.328,19 | +404,28 |
| Congelado, sin fricción | +2,20 % | 12,04 % | 178/438 | −81,50 | +301,00 |
| Congelado, completo | −17,37 % | 21,93 % | 164/434 | −592,88 | −1.144,10 |

| Factor activado | Atribución en puntos de retorno, afinado | Congelado | Retorno afinado quitando **solo** ese factor del completo |
|---|---:|---:|---:|
| Comisión (USD 3,50 por lado y 100.000 EUR) | −11,62 | −7,51 | +1,00 % |
| Deslizamiento (mercado/stop) | −8,51 | −5,75 | −0,84 % |
| Penetración de 1 pip para TP intrabar | −7,46 | −3,48 | −4,66 % |
| Spread por horario | −6,23 | −2,62 | −1,88 % |
| Swap firmado por lado | −2,74 | −0,21 | −6,99 % |
| **Brecha anual completa** | **−36,56** | **−19,56** | |

Las contribuciones reparten exactamente las interacciones promediando los
120 órdenes posibles de activación. No confundirlas con la última columna:
quitar sólo la comisión del afinado mejora el retorno en 10,24 puntos,
no en 11,62. Ni siquiera bajar el deslizamiento a cero, conservando todo
lo demás, da una cuenta positiva. La penetración del TP no es un pago:
con ella cambia si se ejecuta un límite y desde cuándo la ranura queda
disponible. Son supuestos del simulador, no mediciones del broker.

**Conciliación adicional.** Los débitos anotados en el libro completo afinado
son USD 616,35 de spread, 852,92 de deslizamiento, 1.101,29 de comisiones
y 242,58 de swap neto desfavorable. No volver a restarlos del P&L; tampoco
su suma debe igualar la brecha de dos cuentas con cronología y tamaños distintos.
Las compras pasan de +1.288,39 a −1.328,19; las ventas siguen positivas en
este panel. No es evidencia para prohibir compras ni seleccionar solo ventas.

**Decisión.** Mantener la estrategia de dos fases como referencia de investigación;
no relajar el perfil ni promover a demo. Conservar 2024 como diagnóstico
histórico ya examinado. Siguiente comprobación: repetir el desglose con
los pronósticos cronológicos archivados de 477, en años anteriores y con
la misma política y costes de 467; distinguir un patrón que se repite de
una particularidad de 2024 antes de proponer cambios de entrada o salida.

[64 cuentas](accounts.csv) · [efectos con rango marginal y desglose por lado](attribution.csv)
· [huellas de entradas y paridad](receipt.json).

```bash
OPENBLAS_NUM_THREADS=1 python -m tools.role549_execution_bridge "$SRC461" "$MARKET461" "$RECIPE61" "$REAL467"
python -m pytest -q tests/test_role549_execution_bridge.py
```
