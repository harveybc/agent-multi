# 605. Resultado con competencia real por una ranura simulada

Replay 2020–2023 continuo, 24.025 decisiones, 10.000 USD iniciales, sin
reinicio anual ni reentrenamiento. La propuesta 7 compara dos actores 7
congelados; cuando uno dice NOP y el otro BUY o SELL, propone ese lado. Las
acciones BUY contra SELL no son un desacuerdo de apertura frente a espera.
La política de continuación controla las demás decisiones, también el cierre.
No se filtró por las 85 parejas de 603 ni por las 148 horas originalmente planas.

| Política | Apertura | Saldo final USD | Retorno neto | Máx. DD equity | Órdenes totales | Señales con posición / aperturas en señal |
|---|---|---:|---:|---:|---:|---:|
| 7 | Nativa | 10.087,13 | +0,87 % | 12,76 % | 1.114 | 50 / 1 |
| 7 | Original | 10.586,43 | +5,86 % | 10,97 % | 1.187 | 58 / 94 |
| 7 | Inversa | 8.820,24 | −11,80 % | 21,01 % | 1.195 | 57 / 95 |
| 19 | Nativa | 16.305,26 | +63,05 % | 6,76 % | 1.175 | 43 / 18 |
| 19 | Original | 16.541,81 | +65,42 % | 5,80 % | 1.249 | 50 / 102 |
| 19 | Inversa | 14.858,67 | +48,59 % | 7,21 % | 1.249 | 50 / 102 |

Cada brazo original tuvo 198 propuestas, sin segundo intento: 58/50 con
posición, 46/46 rechazadas en plano y 94/102 ejecutadas. Frente a la política
nativa, ocho propuestas adicionales en cada continuación encontraron la
ranura ocupada; una antes ocupada quedó libre con 19, ninguna con 7.

**Diferencia original menos nativa.** Con 7, el neto de operaciones que
abrieron en una hora propuesta varió +718,31 USD y el resto del libro
−219,01 USD, total +499,30 USD. Con 19: +203,37 y +33,18, total +236,55 USD.
El bruto adicional fue +819,77 / +625,47 USD; costes adicionales
+320,47 / +388,92 USD, ya descontados. El resto del libro incluye cambios
de tamaño y oportunidades desplazadas; no es el precio causal de un único
bloqueo. No multiplicar el resultado de 604 por el número de señales.

| Año independiente desde 10.000 USD | Original − nativa, USD (7 / 19) |
|---|---:|
| 2020 | +220,32 / +194,88 |
| 2021 | +11,76 / +196,51 |
| 2022 | +1,90 / −320,61 |
| 2023 | +233,06 / +31,90 |

Los saldos y órdenes de las diez cuentas de control coinciden con 601 y
todos los libros concilian neto y costes. La política original mejora el
conjunto, no todos los años. Años TRAIN de estos actores; 2024 intervino en
la selección de sus checkpoints. No es una prueba independiente ni habilita
promoción. Siguiente contraste: mantener sin cambios las tres políticas y
aplicarlas a un período posterior no usado para seleccionar los actores,
previa comprobación de cobertura de las mismas entradas y costes.

[Protocolo](PROTOCOL.md) · [Contrastes con la cuenta nativa](RESULT.json) ·
[Cuentas continuas](accounts-0.json) · [Bitácora continua](events-0.csv).
Para reproducir con los archivos de señales y entorno autenticados de 601:

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dest="$(mktemp -d)"
printf '%s\n' 0 2020 2021 2022 2023 | xargs -P3 -I@ python tools/role605_sequential.py @ "$dest"
python -c 'import json,sys; from pathlib import Path; from tools.role605_report import report; print(json.dumps(report(Path(sys.argv[1])),indent=2))' "$dest"
```
