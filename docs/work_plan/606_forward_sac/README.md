# 606. La ventaja de apertura no se sostiene en 2025

EURUSD H1, 2 de enero a 31 de diciembre de 2025, 5.903 decisiones y
60 desacuerdos NOP/dirección del grupo 7. Una cuenta simulada de 10.000 USD
por brazo y continuación; pesos, regla, SL/TP, volumen, máscara, costes y
cierre idénticos a 605. Sin ajustes de parámetros en este año.

| Continuación | Apertura | Retorno | Saldo final USD | DD máximo | Órdenes | Propuestas ejecutadas |
|---|---|---:|---:|---:|---:|---:|
| 7 | Sin intervención | −16,51 % | 8.348,88 | 20,62 % | 283 | 0 |
| 7 | Original | −20,31 % | 7.968,85 | 24,32 % | 296 | 26 |
| 7 | Inversa | −15,86 % | 8.414,15 | 19,48 % | 298 | 26 |
| 19 | Sin intervención | −8,79 % | 9.121,05 | 13,87 % | 269 | 3 |
| 19 | Original | −10,95 % | 8.904,62 | 15,51 % | 291 | 29 |
| 19 | Inversa | −8,79 % | 9.121,44 | 13,96 % | 292 | 28 |

**Original menos sin intervención:** −380,03 USD / −216,43 USD frente a
+499,30 / +236,55 en TRAIN. Con 7, la diferencia bruta fue −364,49 y
los costes adicionales +15,53; con 19, −160,71 y +55,72. No es sólo
fricción. En las órdenes abiertas en horas propuestas, el diferencial neto
fue −407,01 / −105,39 USD; en el resto del libro +26,98 / −111,04 USD.
El resto no es crédito causal por un bloqueo individual. De las 60 propuestas
originales, 19/16 llegaron con posición y 15/15 fueron rechazadas con cuenta
plana, respectivamente. Invertir aporta +65,27 / +0,39 USD frente a nativa,
pero ambos saldos inversos también perdieron. No adoptar el espejo.

**Control de identidad.** Se recuperaron las ramas en el paso 128 de 599 por
reproducción determinista con los datos originales (sin entrenar en 2025).
Ambas semillas reprodujeron el historial de métricas archivado y los
vectores de acciones de 600. Al recargar los pesos de inferencia y extender
el reloj se verificaron exactamente ventanas, timestamps y soporte de las
30.859 filas previas y todas las acciones previas de las ramas utilizadas.

**Control de disponibilidad.** Se reconstruyó la población padre completa
(120 columnas) con los parámetros históricos del consumidor. La red lee
61 columnas con su escala fija y 13 slots de stride 2. En 2024 se verificó
el patrón de finitud de todas las columnas y equivalencia numérica de las
61 seleccionadas en las 6.221 filas. La truncación en la barra
2025-07-02 05:00 UTC reprodujo las últimas 25 filas de los productores.
Las 6.193 filas H1 de 2025 tienen las 61 entradas finitas; sólo 5.928 tienen
las 120 finitas. Las 265 filas incompletas se concentran en octubre
(wavelet USD; algunas también sin factor FX). La ventana y el paso terminal
dan las 5.903 decisiones. Los huecos no se interpolaron. La verificación
de alineación de EURUSD dio desfase cero en las 53 semanas evaluadas.
Los 56 canales deterministas coinciden con el panel 496; sus cinco canales
aprendidos **no** se importaron del predictor.

**Decisión:** cerrar la regla como candidata a promoción. 2025 no fue usado
para seleccionar estos actores, aunque ya se estudió con otra estrategia.
La prueba es histórica y con costes modelados, no ejecución de broker.
Conservar como control negativo; no reajustar umbrales, dirección ni semilla
en este período. Antes de un nuevo entrenamiento, contrastar en desarrollo
la estabilidad temporal de ambos componentes: dirección de apertura y
política que gestiona la cuenta.

[Protocolo](PROTOCOL.md) · [Cuentas y costes](RESULT.json) ·
[Libro de propuestas](events-2025.csv) · [Cobertura y hashes](inputs.json) ·
[Actores 7](actors-7.json) y [19](actors-19.json).

Reproducción con el entorno original y las fuentes locales autenticadas:

```bash
/var/tmp/discrete-sac-probe-venv/bin/python -m tools.role606_pipeline "$(mktemp -d)"
```
