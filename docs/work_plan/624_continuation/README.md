# 624. Continuacion H4, restauracion y disponibilidad

Testigo de integracion, no calificacion B0. Se parte de los cuatro checkpoints
finales de la primera epoca de [623](../623_real_cuda/README.md). Cada epoca
adicional incluye los cuatro ejercicios de FIT, 1.305.679 etiquetas sin
reemplazo, lote 512 y 30.188 proyecciones por experto; el monitor no entrena.
El replay de cuenta usa el mismo capital inicial (10.000 USD), costes y riesgo.
No se seleccionan horizontes, arquitecturas ni semillas con estos resultados.

| Rama | Neto FIT USD | Entradas FIT | Neto monitor USD | Entradas monitor | DD monitor |
|---|---:|---:|---:|---:|---:|
| Epoca 1, origen compartido | -3.058,35 | 1.260 | -96,57 | 50 | 2,44% |
| Epoca 2, continuacion | -6.852,00 | 4.161 | -1.968,84 | 801 | 21,36% |
| Epoca 3, continuacion | -2.769,69 | 4.027 | -2.313,27 | 817 | 24,91% |
| Epoca 3 alternativa, restauracion forzada | -2.929,14 | 921 | -12,00 | 35 | 2,51% |

**Que se probo.** En la rama normal se heredan Adam, pesos, buffers y RNG;
cambia la permutacion por epoca. Con retornos reales, LR 3e-4, gracia 20 para
reducir y 100 para ES, no hubo reduccion ni parada natural. El primer candidato
elegible es la epoca 2 (>2 entradas semanales en monitor); eso no es promocion.
Para el test alternativo se inyecta una traza **solo al controlador de prueba**
que hace elegible el ancla 1 y pide restaurarla en su evento 40. Los trabajadores
usan pesos y Adam reales del ancla 1, LR 6e-5, pero RNG y orden temporal de la
continuacion a epoca 3. No se entrenaron 40 epocas. La intervencion cambia dos
cosas (ancla y LR); no permite atribuir el efecto economico solo al LR.
La rama alternativa tiene 0,67 entradas/semana en monitor: no califica por actividad.

El [recibo](RESULT.json) incluye las proyecciones por hash y libros por rama.
[CSV](CURVE.csv) y [PNG](CURVE.png) muestran retornos netos anualizados desde
epoca 1 (no hay medicion de epoca 0 en 623). El observador marca **no evaluable**,
no parada por paciencia. [Repeticion](REPEAT.json): dos continuaciones desde
los mismos checkpoints, no dos semillas; mismos resultados. Las 8 cuentas
comparadas incluyen los dos libros del punto de partida compartido.

**Disponibilidad.** [Inventario y detalle por fecha](INPUTS.json): 48 entradas
derivadas de mercado EURUSD, 8 de calendario/sesion, 5 de productores ajustados
previamente (evidencia 619). Los cuatro cruces adicionales condicionan el reloj
de admision, no son cuatro entradas nuevas. Los 120.752 pares cruce-decision
tienen barra H1 en archivo; 120.736 se reproducen desde ambas M30 a tolerancia
1e-12. Los otros 16 carecen de M30 completas; cero discrepancias OHLC en pares
completos. Esto no prueba la hora de recepcion ni que las barras faltantes
se recibiesen en tiempo real. No imputar precios ni dar por satisfecho D1.

**Reproduccion:** `DUAL_HOST=<dual> bash tools/run_role624.sh <replica-622> <salida-623>`.
Requiere checkpoints de rol y snapshot de codigo en sus ubicaciones originales.
En paralelo: dos cierres en CUDA, dos aperturas secuenciales en otra GPU y
auditoria del reloj en CPU. Tras la barrera se ejecutan ambos libros por rama y
se genera el informe. Para comparar dos ejecuciones usar `tools.role624_repeat`.
Siguiente paso: tratar el reloj retrospectivo y el certificado de recepcion como
dos contratos distintos. Antes de B0 faltan la admision de los origenes y el
entrenador de campana con epoca cero y decisiones del scheduler real en linea;
este testigo solo ensaya el mecanismo distribuido y un evento de prueba.
