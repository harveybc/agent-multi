# 496. Esperar en efectivo: control sin presupuesto futuro

28 de noviembre de 2026. Continúa las tareas 1, 2 y 4 del
[checkpoint 487](../487_MASTER_PLAN_CHECKPOINT.md). La recalibración 495 sigue
cerrada: este contraste es del selector estacional, no del actor SAC.

## Resultado de archivo

Retorno neto porcentual. Cada cuenta anual comienza con USD 10.000; la última
fila encadena los cuatro retornos del mismo brazo/semilla. Los percentiles son
de políticas aleatorias en el MISMO mercado, no intervalos de generalización.

| Año | Disponible | Pausa por BUY rechazada | Azar P05 | Azar mediana | Azar P95 | Azar ≥ señal / 1.024 |
|---|---:|---:|---:|---:|---:|---:|
| 2020 | +1,75 | +3,61 | +1,12 | +9,14 | +28,43 | 849 |
| 2021 | −11,87 | −21,42 | −24,51 | −19,58 | −11,62 | 736 |
| 2022 | −6,33 | +18,59 | −8,04 | +7,13 | +21,30 | 87 |
| 2023 | −2,33 | +16,14 | +6,12 | +10,56 | +17,36 | 62 |
| Compuesto | −17,96 | +12,14 | −12,10 | +6,49 | +30,72 | 372 |

La señal mejora 30,10 puntos frente a permanecer disponible, pero 36,33 %
de los controles la igualan o superan sin conocer cuántas pausas habrá.
Ningún año supera el P95. En 2021 incluso aumenta el drawdown realizado de
17,73 % a 25,49 %. No atribuir la mejora a que las BUY rechazadas predigan
cuándo conviene esperar. No es una confirmación nueva ni justifica una demo.

## Comprobaciones

- [Protocolo previo](PROTOCOL.md): 13 semanas cerradas de historia por franja
  UTC; sin acceso al volumen de pausas de la semana que se está simulando.
  Generador PCG64, SeedSequence([496, índice de trayectoria, año]), dos
  uniformes por origen/semilla aun estando ocupado.
- Se reprodujeron entradas, salidas, saldos, compras, ventas, pausas y
  drawdown de 485. Con duración de bloqueo deshabilitada, los tres brazos
  coinciden en los indicadores. Anular la salida y el PnL de las operaciones
  denegadas no cambia los resultados comprobados; alterar la última semana
  no cambia su propia calibración ni las entradas deterministas anteriores.
- [Retornos](returns.csv) y [cuentas por semilla y año](paths.csv.gz):
  −2 = disponible, −1 = señal, 0–1023 = azar; exposición en horas con
  posición, semanas observadas sin aperturas, y entradas de disponible
  ausentes en cada brazo. Costes simulados, mismo perfil que 485; ni
  drawdown intrabar ni fills de broker.

## Año posterior

2025 es el año candidato para el contraste sellado. **No faltan las barras
ni las 61 entradas.** El archivo de precios de la receta cubre exactamente
las 6.193 horas abiertas según el calendario archivado, sin interpolación.
El reloj del archivo marca disponibilidad al cierre H1, no recepción de
red. Se reconstruyeron las 61 columnas en orden usando el estado original
del fold 2023 para comprobar el productor, no para sustituir un ajuste
2025. Las 56 columnas deterministas se verificaron sobre 6.221 barras
archivadas de 2024. En 2025-07-02 05:00 UTC se truncó el histórico y la
ventana de 13 × 61 reprodujo el resultado sin truncar. Ver [inventario con
hashes y orden de columnas](inventory.json).

El calendario es uno **operativo de investigación**, no prueba de recepción
histórica: comprobar para cada excepción usada que la fecha del aviso
precede la decisión que la utiliza. El plazo de desalojo de 12 h usa ese
calendario. Aún no hay un panel 2025 calificado de predicciones cortas y
largas. La siguiente tarea es la 3: reconstruir el fold nominal (2021–2024
previos a 2025, 42 meses de ajuste y 6 de monitor), purgar etiquetas que
maduren tras cada corte, verificar el calendario y congelar inferencia,
estado de los productores y costes. Para iniciar el control aleatorio en
enero hay que reconstruir también las últimas 13 semanas maduras de 2024,
no saltar de diciembre de 2023 a enero de 2025. Solo entonces ejecutar la
tarea 5. No se calcularon rendimientos de 2025, no hay shadow en marcha
y no se cambiaron servicios ni ventanas de entrenamiento.

Código reproducible: [preparación](../../../tools/role496_prepare.py),
[replay con verificaciones](../../../tools/role496_replay.py) e
[inventario y prueba por truncación](../../../tools/role496_inventory.py).
