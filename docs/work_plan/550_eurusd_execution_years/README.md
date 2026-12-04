# 550. Dos años pierden antes de costes y otros dos cambian de signo

[Protocolo previo](PROTOCOL.md), `b3319d71`. Cuatro pares de pronósticos
cronológicos EURUSD corto/largo de 477, misma política de cuenta 467 que en
549. 14.360 orígenes, 128 cuentas contrafactuales; USD 10.000 al inicio
de cada año y combinación. No se ajustó la política, no se sustituyeron
predicciones por el futuro ni se evaluaron modelos nuevos.

| Año | Sin fricción | Perfil completo | Brecha (pp) | DD completo | Ganadas / órdenes completas | Neto BUY / SELL (USD) |
|---|---:|---:|---:|---:|---:|---:|
| 2020 | −27,90 % | −47,20 % | −19,30 | 50,56 % | 137 / 415 | −2.722 / −1.997 |
| 2021 | −0,51 % | −19,06 % | −18,55 | 30,15 % | 142 / 405 | −2.633 / +727 |
| 2022 | +2,06 % | −21,41 % | −23,47 | 30,67 % | 157 / 416 | −2.027 / −114 |
| 2023 | +12,79 % | −7,68 % | −20,47 | 24,85 % | 162 / 430 | −459 / −309 |

La columna sin fricción proviene de otra trayectoria completa, no de
devolver las comisiones a las mismas operaciones. Las 4 cuentas completas
reproducen los controles originales de 505 en actividad, aciertos,
early_sl, retorno y DD. Para las cuentas sin fricciones se compararon
las 19 columnas del libro con la ejecución nativa sin perfil.

| Contribución Shapley al retorno anual en pp | 2020 | 2021 | 2022 | 2023 |
|---|---:|---:|---:|---:|
| Comisión | −5,63 | −7,90 | −8,75 | −10,10 |
| Deslizamiento | −6,20 | −3,89 | −7,05 | −5,58 |
| Spread horario | −4,01 | −1,96 | −8,91 | −1,40 |
| Swap firmado | −1,24 | −2,36 | −1,34 | −1,26 |
| Penetración del TP intrabar | −2,21 | −2,45 | **+2,57** | −2,13 |

**Interpretación.** La fricción empeora los cuatro años; la comisión es la
mayor contribución individual en dos, no en todos. Quitar únicamente la
comisión del perfil completo deja −42,10 %, −11,48 %, −13,31 % y +1,83 %.
La penetración del TP cambia la trayectoria de la cuenta, no es una tarifa:
en 2022 su contribución media entre órdenes de activación es positiva. No
demuestra que endurecer los límites mejore la estrategia en otro año. No
sumar las columnas de retornos entre años ni interpretar estos escenarios
como datos reales de ejecución de un broker.

**Qué cambia respecto a 549.** El hecho de que toda la ganancia sin fricciones
de 2024 desapareciera al pagar costes se repite en 2022 y 2023, no en los dos
años que ya perdían. Las compras son netamente negativas en los cuatro años
completos; las ventas sólo son positivas en 2021. No hay base aquí para una
regla SELL exclusiva. El panel 2024 tenía otro vintage de predictor y los
años históricos solapan el desarrollo de la política: no es una confirmación
prospectiva ni evidencia de que una sola fricción explique todo.

**Decisión.** Mantener los costes y no promover ni reoptimizar. Antes de
cambiar el selector, aislar en los mismos fills históricos de 467/477,
sin reinversión de posiciones liberadas, el valor del cierre discrecional
frente a mantener SL/TP/calendario, y separar después ese efecto de la
reocupación de la cuenta. Es una prueba del componente de salida, no un
plan para seleccionar un lado por el resultado de estos años.

[Cuentas y conteos](accounts.csv) · [atribución y efectos por lado](attribution.csv)
· [libros de ambos extremos](endpoint_books.csv.gz) · [huellas de archivos y pronósticos](receipt.json).

```bash
OPENBLAS_NUM_THREADS=1 python -m tools.role550_execution_years "$SRC461" "$MARKET461" "$RECIPE61" "$FOLDS477"
python -m pytest -q tests/test_role549_execution_bridge.py tests/test_role550_execution_years.py
```
