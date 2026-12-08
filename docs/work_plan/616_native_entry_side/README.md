# 616. El lado del cabezal no mejora al 7 en las entradas del 7

Sólo aperturas nativas ejecutadas. Se reprodujo exactamente el libro del 7
con su calendario histórico, la dirección de cada fill y el neto de cada
orden. En 2024 las ramas BUY/SELL (primera orden y continuación) coinciden
con 612 en las 186 horas. Se usaron los seis cabezales finales, sin ajuste,
sin reentrenamiento y sin 2025. Mayor puntaje entre BUY y SELL; no existe
la opción de cancelar y un empate mantiene el lado original.

| Lado en 2024 | Cambios / 186 | Neto primera orden USD | Diferencia USD/orden | Retorno secuencial | DD máx. | Horas omitidas |
|---|---:|---:|---:|---:|---:|---:|
| Original de 7 | 0 | +8,02 | 0 | +14,92 % | 4,67 % | 0 |
| Planas 7 | 74 | −0,51 | −8,53 | −1,00 % | 5,87 % | 3 |
| Todas 7 | 61 | +2,19 | −5,83 | +3,66 % | 5,93 % | 1 |
| Planas 19 | 76 | +1,16 | −6,86 | +1,46 % | 4,98 % | 1 |
| Todas 19 | 90 | −2,03 | −10,05 | −4,15 % | 5,81 % | 3 |
| Planas 43 | 57 | +1,75 | −6,28 | +3,18 % | 4,96 % | 2 |
| Todas 43 | 66 | −3,62 | −11,64 | −5,75 % | 8,50 % | 1 |
| Invertir siempre | 186 | −9,67 | −17,69 | −14,77 % | 15,23 % | 9 |

La comparación primaria usa exactamente las mismas horas, saldo antes de
abrir y gestor nativo; compara el neto medio después de costes. La
simulación secuencial secundaria parte de 10.000 USD, puede perder horas
del reloj fijado, y no puede agregar ninguna. No es la suma de las ramas.

Con igual peso por cabezal, el diferencial primario pasó de +2,44 USD por
orden en TRAIN (1.114 aperturas) a −8,20 en validación. En los cuatro
trimestres de 2024 fue −7,59 / −14,61 / −1,14 / −8,08 USD. En 40 compras
nativas, −3,46; en 146 ventas nativas, −9,50. Incluso devolviendo el
control a 7 al tick siguiente, el diferencial hasta el cierre semanal fue
−7,29 USD por hora de apertura. No sumar estos horizontes solapados.

En discrepancias de 2024 con máximo puntaje positivo, cambiar de lado
costó 20,50 USD por cambio (241 observaciones cabezal-orden); si ninguno
era positivo, 23,00 USD (183). Son observaciones repetidas de las mismas
186 oportunidades, no 424 órdenes independientes.

**Decisión:** cerrar la sustitución de lado como candidata con estos
cabezales. En 615 superaban al control sin puntaje en horas donde 7
esperaba; en las horas donde 7 sí abrió, ninguno superó su lado. Conservar
el actor 7 completo como referencia, sin usar estas cifras de validación
para promoverlo a demo o reajustar el umbral.

[Protocolo](PROTOCOL.md) · [Resultados secuenciales](RESULT.json) ·
[Por trimestre y lado](paired.csv) · [Libro emparejado](orders.csv.gz).

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. /var/tmp/discrete-sac-probe-venv/bin/python tools/role616_side.py "$(mktemp -d)"
```
