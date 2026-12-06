# 569–573. Continuidad entre experimentos y cotización ejecutable

**Incidente.** El protocolo 568 cerró correctamente el candidato y sus dos
servicios acabaron con éxito. El temporizador 568 era un recolector que se
deshabilitaba tras verificar las copias. No había despachador del plan para
tomar una tarea independiente. No era un fallo de CUDA ni faltaba autorización.

**Cambio operativo.** En Omega se instaló y habilitó el temporizador de
usuario `agent-multi-plan.timer` (cada cinco minutos y al inicio de sesión
de servicios). Lee [la cola versionada](queue.json). `after` permite continuar
tras el cierre de una rama; `requires` exige un veredicto concreto. Los trabajos
independientes posteriores se intentan aunque un trabajo anterior falle.
Una excepción técnica tiene hasta tres intentos, uno por despacho; nunca se
convierte en un resultado científico. Los trabajos han de ser repetibles si
el proceso cae antes del recibo. Hay un bloqueo de ejecución y recibos por ID
y especificación. Cambios de experimento requieren un nuevo ID.

Estado local: `~/.local/state/agent-multi/master-queue/QUEUE_STATUS.json`.
Una cola agotada significa exactamente eso: el temporizador sigue habilitado,
pero no hay experimento ejecutándose hasta registrar otro trabajo. No extrae
órdenes de la prosa ni enciende GPUs por sí solo. Segunda invocación verificada:
los seis recibos conservaron un intento, incluido el importado de 568.

**Campañas con sucesores ejecutables (590+).** Registrar la campaña completa
en la cola, con un manifiesto como [590](../590_block_campaign/campaign.json):
trabajos, dependencias, ramas de éxito y descarte, y un único informe terminal
alcanzable desde todos los pasos. No dejar un contraste aprobado descrito
únicamente como «siguiente» en prosa. El validador rechaza hojas huérfanas.
El temporizador despacha toda la ruta aplicable en una invocación; no necesita
una confirmación por paso. Una interrupción puede repetir el trabajo en curso,
no los que ya tengan recibo satisfactorio. No se crean investigaciones nuevas
ni se promocionan políticas implícitamente al agotar el manifiesto.

Comprobación sin ejecutar trabajos: `python -m tools.role569_plan_queue --check`.
Estado sin despachar: `python -m tools.role569_plan_queue --status` (proceso
activo comprobado por PID y argumento de destino, más el último despacho).
El informe de cada campaña aparece en `campaign_reports`. El trabajo 596
escribe tanto JSON como Markdown. Reejecutar el servicio con la campaña
terminada no repite ningún ensayo.

| ID | Ejecución real (USDJPY 2018–21) | Decisión |
|---|---|---|
| 569 | 6.543 horas de 60 minutos válidos con H1 válido de FXCM; 549 difieren en uno o más campos bid/ask. | No suponer equivalencia de velas, ni con la fuente G10 de indicadores. |
| 570 | 5.600 orígenes originales; 4.797 con dos H1 admisibles; sólo 380 reproducen ambos márgenes M1. Cambió el signo de neto positivo en 113 BUY y 118 SELL. | No sustituir fill al minuto por open horario. Las 803 exclusiones incluyen filtros de calidad, no necesariamente ausencia de precio. |
| 571 | Se exportaron las cuatro diferencias de precio de las 4.797 operaciones coincidentes y se reconstruyeron los dos netos. | Fixture de ejecución, no ejemplos nuevos ni entradas del agente. |
| 572 | Ajuste 2018–20: 3.543 filas. Evaluación 2021: 1.254. Energy score 0,89230 incondicional vs 0,77246 condicionado por hora UTC y spread de apertura; delta -0,11984, IC semanal [-0,14347; -0,09627]. | Habilita exportar un modelo empírico del primer minuto en el subconjunto coincidente. No demuestra P&L. |
| 573 | Biblioteca reajustada a los cuatro años: 4.797 observaciones conjuntas, 64 vecinos. | Solo investigación. No sustituye al generador de regímenes, precios e indicadores; no habilita entrenamiento downstream. |

[Protocolo](PROTOCOL.md) · [Estado del despacho](evidence/QUEUE_STATUS.json) ·
[Paridad anual](evidence/569-hour-parity/annual.csv) ·
[Aperturas y cambios de signo](evidence/570-execution-grain/annual.csv) ·
[Evaluación de la distribución](evidence/572-minute-model/result.json).
Las comparaciones son de disponibilidad y calidad o internas a TRAIN; no se
usó 2022, test, el proveedor ni la cuenta demo.

**Trazabilidad.** Rechazo local, sucesor condicional, alcance de un fallo,
validación de dependencias, no repetición y controles del minuto:
`tests/test_role569_plan_queue.py` y `tests/test_role572_minute_model.py`.
Para reproducir: instalar los dos archivos `tools/agent-multi-plan.*` en
`~/.config/systemd/user/`; enlazar `dispatch.py` en
`~/.local/share/agent-multi-plan/` a `tools/role569_plan_queue.py` del
worktree, y `python` al intérprete con las dependencias de 539.
Ejecutar `systemctl --user daemon-reload` y
`systemctl --user enable --now agent-multi-plan.timer`. Inspeccionar
`systemctl --user list-timers agent-multi-plan.timer` y los recibos del estado local.
