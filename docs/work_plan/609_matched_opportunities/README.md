# 609. Comparación de aperturas del mismo lado, reloj y volatilidad

En TRAIN 2020–2023 se lograron 140 parejas, todas ejecutables. En cada hora
se mide abrir menos esperar desde 10.000 USD, con continuación 7, costes
y liquidación semanal de 608. Después se contrasta ese valor entre horas.
No se reentrenó ni se evaluó 2024/2025.

| USD medios por pareja | Primera orden | Operaciones posteriores | Neto hasta el cierre |
|---|---:|---:|---:|
| Abrir en la hora exclusiva de 19 frente a esperar | +4,22 | +1,25 | +5,47 |
| Abrir en la hora exclusiva de 7 frente a esperar | +0,77 | +0,68 | +1,45 |
| Diferencia: 19 menos 7 | +3,45 | +0,57 | +4,02 |
| Diferencia en BUY (46 parejas) | −1,96 | +3,49 | +1,53 |
| Diferencia en SELL (94 parejas) | +6,09 | −0,86 | +5,23 |

**Consistencia temporal.** Diferencia neta por pareja: 2020 +2,08 USD
(32), 2021 −7,80 (28), 2022 +12,60 (42), 2023 +4,87 (38). En 2021 la
primera orden aportó −10,84 y la continuación +3,05. Agrupando por semana
de la apertura del 19: 49 positivas, 35 negativas y 1 neutra al centavo
en 85 semanas. Mediana de medias semanales +1,24 USD; cuartiles −21,01 y
+26,81. Las dos horas de una pareja pueden caer en semanas distintas.
Son descripciones, no pruebas con observaciones independientes.

**Cobertura.** De las 1.379 aperturas ejecutables exclusivas de 19 se
emparejaron 140 (10,2 %); de las 1.368 de 7, 140 (10,2 %). El filtro
horario conservador heredado de 603 excluyó 7 y 23 aperturas,
respectivamente, que 608 sí pudo ejecutar. No son rechazos del motor.
Fuera de las parejas, abrir frente a esperar dio +2,60 USD para 19 (1.239
horas) y −1,44 para 7 (1.228). Esas dos medias no están emparejadas.

**Sensibilidad descriptiva posterior.** Sin cambiar el panel primario,
excluir cualquier semana (descartando parejas si cualquiera de sus horas
cae en ella) deja la media global entre +2,63 y +5,19 USD. En 2021 el
intervalo correspondiente es −18,06 a −2,99: una sola semana no explica
el cambio de signo. Ese año, cuatro parejas BUY dieron −41,15 USD de media
y 24 SELL −2,24. Al excluir 2022, los otros tres años juntos dan apenas
+0,34 USD/pareja. Estos rangos no son intervalos de confianza.

**Decisión.** La ventaja media del 19 sobrevive al emparejamiento en este
subconjunto; no es estable cada año ni implica que sus entradas BUY sean
mejores por sí mismas. No promover la política ni ajustar una regla para 2021.

[Protocolo](PROTOCOL.md) · [Plan sin resultados](plan.csv) ·
[Parejas](pairs.csv) · [Semanas](weeks.csv) · [Resultados](RESULT.json).

Reproducción desde la raíz: `PYTHONPATH=. CUDA_VISIBLE_DEVICES="" /var/tmp/discrete-sac-probe-venv/bin/python tools/role609_matched.py "$(mktemp -d)"`.
