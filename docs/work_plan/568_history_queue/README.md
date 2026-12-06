# 568. Cola autónoma: 5.600 frente a 7.701 ventanas reales USDJPY H6

**Resultado: seis entrenamientos completos; no promover.** Con el prefijo real,
el MAE normalizado del monitor aumentó frente al original para ambas semillas:
delta medio +0,0002951, IC semanal 95 % [-0,0038824; +0,0045048]. Frente al
control de actualizaciones, +0,0000269 [-0,0051311; +0,0052603], con signos
distintos por semilla. No se demuestra deterioro, pero tampoco mejora.
Todos pararon por paciencia 80, después de 179–180 épocas. Con las entradas
adicionales, los mejores monitores llegaron en las épocas 1 y 2. No atribuir
el resultado a que no se diera tiempo al ajuste. Se midió este prefijo, este
objetivo y este monitor, no el efecto universal de la cantidad de historia.

[Tabla de los seis campeones](REPORT.md) · [Decisión automática](RESULT.json)
· [Recarga CPU y movimiento L2 por componente](cpu_reload.csv). La máxima
diferencia absoluta CPU/GPU en cualquier predicción fue 0,0000051 pb; se
verificaron 16.848 valores (6 x 1.404 x 2). Cada directorio de brazo contiene
sus curvas, predicciones y recibo; los pesos están duplicados en origen y espejo.

[Protocolo anterior a la corrida](PROTOCOL.md). Dos secuencias paralelas,
cada una en una GPU dedicada. Por dispositivo: ajuste original, ajuste
con prefijo, control con tantas actualizaciones por época como el ampliado
pero sin ninguna fila nueva. La semilla de lotes/dropout permanece igual
dentro de la comparación, aunque el orden de una permutación depende de su
longitud. No comparar dispositivos como si sólo difirieran en hardware.
El control iguala el presupuesto por época, no necesariamente el total de
pasos hasta la parada. La escala del objetivo es la original en los tres brazos.

Cada servicio comprueba la integridad del paquete antes de iniciar. Guarda
modelo, momentos de Adam, campeón, época y contadores mediante sustitución
atómica al completar cada época. Una restauración retoma la época siguiente;
los lotes y dropout tienen semillas por época. Ante un error reintenta, con
límite de cuatro arranques en diez minutos. Nunca salta un brazo fallido.
La última secuencia agrega los seis libros de predicciones y los intervalos
por semanas. Otro servicio recoge cada minuto los resultados y pesos ya
cerrados, verifica los hashes y reproduce la inferencia con CPU antes de
desactivar su temporizador. No envía órdenes, no usa test ni reserva Dragon.

**Componentes operativos** (en `tools/`):

- `role568_prepare.py`: valida datos y el estado inicial completo contra 548 y 567.
- `role568_worker.py`, `role568_start.sh`, `role568@.service`: dos instancias
  de systemd de usuario, 7 y 31, visibles con `systemctl --user status role568@7 role568@31`.
- `role568_collect.sh`, `role568-sync@.timer`, `role568-sync@.service`,
  `role568_report.py`, `role568_audit.py`: copia incremental y auditoría local.
- Los artefactos de cada semilla y brazo incluyen `epochs.csv`, `curves.png`,
  `pred.csv`, `champion.pt` y `done.json`. En el origen hay también
  `resume.pt`; en el espejo local `~/.local/state/agent-multi/568-history/`
  quedan los seis campeones, `REPORT.md`, `RESULT.json` y `cpu_reload.csv`.

La inferencia de la auditoría no depende de cargar un checkpoint de SAC:
reconstruye directamente DoubleTCNExtractor y la cabeza 208→2 de margen.
No se han cambiado los indicadores, el calendario, el codificador ni 2022.
El monitor sirve para seleccionar la época y no constituye confirmación
independiente. Sin pasar los dos controles no se lanza otro entrenamiento.
