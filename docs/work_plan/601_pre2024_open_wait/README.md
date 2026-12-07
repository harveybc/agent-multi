# 601. Abrir frente a esperar antes de 2024

**Resultado:** en los ticks de desacuerdo de la semilla 7, abrir mejoro la
cuenta en promedio; en los de la 19, la empeoro. Solo **una** apertura
ejecutable coincidio en hora y direccion entre semillas. No se puede atribuir
la diferencia de medias solo a la politica posterior: cambian las oportunidades.

Los cuatro controles continuos reprodujeron retornos y numero de operaciones
en las 24.025 decisiones de TRAIN de 599. Los contrastes individuales usan
cuentas de 10.000 USD reiniciadas cada ano, una sola decision sustituida por
replay, y el saldo al fin del mismo ano. No son retornos acumulables, ni
aperturas escogidas al azar de todo el mercado. El monitor de los campeones
fue 2024; esta prueba no demuestra generalizacion prospectiva.

| Continuacion | Semilla | Ejecuciones / intentos | Semanas con ejecucion | Bruto de cuenta | Coste incremental | Orden neta directa | Efecto posterior | Ventaja neta de abrir | Signos opuestos |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Nativa | 7 | 102/148 | 78 | +9,37 | +2,75 | +9,08 | -2,46 | +6,62 | 6/102 |
| Nativa | 19 | 168/216 | 109 | -2,29 | +2,11 | -3,96 | -0,44 | -4,41 | 13/168 |
| Critico fijo | 7 | 96/142 | 79 | +7,16 | +2,66 | +8,32 | -3,82 | +4,50 | 8/96 |
| Critico fijo | 19 | 162/210 | 109 | -3,47 | +1,88 | -4,27 | -1,08 | -5,36 | 13/162 |

Importes en USD **por apertura ejecutable**. Bruto menos coste y directo mas
posterior explican el mismo neto. El coste incremental incluye la diferencia
de costes posteriores, no solo la comision de apertura. Rechazos fuera de la
media; se verifico que su efecto terminal fue cero. Resultados a favor /
en contra / neutros (menos de un centavo) en la continuacion nativa: 65/29/8
para semilla 7, 75/67/26 para 19. Un signo opuesto excluye empates.

| Ventaja media al abrir; continuacion nativa | 2020 | 2021 | 2022 | 2023 |
|---|---:|---:|---:|---:|
| 7 | +10,62 | +5,64 | +1,92 | +13,03 |
| 19 | +4,21 | -7,31 | -15,97 | +6,01 |

BUY/SELL: +3,40/+16,55 USD (7), -4,79/-3,64 (19). A favor / en contra del
movimiento de las seis horas anteriores: +5,26/+8,42 USD (7; 48/53 casos y
uno sin cambio), +0,62/-11,12 (19; 96/72). La tendencia no ordena igual
los dos paneles. No convertir estas particiones en un filtro optimizado.

**Siguiente contraste:** separar seleccion del tick y efecto de la continuacion.
Fijar la union de horas y lados antes de puntuar; usar el mismo estado plano,
capital, calendario, valoracion terminal y costes en ambas semillas. Ejecutar
abrir/esperar en cada caso bajo las dos continuaciones. Informar por separado
los ticks propuestos por cada semilla y su interseccion. No seleccionar un
umbral ni sustituir el mecanismo de apertura con estos resultados.

[Protocolo](PROTOCOL.md) · [metricas por semilla, ano, lado y tendencia](RESULT.json) ·
[paridad de las cuentas completas](accounts-0.json) ·
[2020](cases-2020.csv) · [2021](cases-2021.csv) · [2022](cases-2022.csv) ·
[2023](cases-2023.csv). Los archivos accounts-YYYY.json incluyen el censo
anual de decisiones y el saldo de referencia de cada brazo.

Reproduccion con el Python del experimento 599, desde la raiz, usando sus
paquetes locales de acciones verificados por SHA-256 (regenerables con 600):

```bash
export PYTHONPATH="$PWD" CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dest="$HOME/.local/state/agent-multi/open601"
python tools/role601_open_wait.py 0 "$dest" &&
  printf '%s\n' 2020 2021 2022 2023 | xargs -P 4 -I@ python tools/role601_open_wait.py @ "$dest"
```
