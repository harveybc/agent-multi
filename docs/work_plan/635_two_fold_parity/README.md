# 635. Dos cortes semanales: misma politica inicial y ausencia de campeon

Prueba tecnica D3 de [618](../618_weekly_qualification/README.md), no calificacion B0. Se toman los cuartetos reales de la epoca 1, semilla 7, del [contrato estricto 634](../634_strict_account_selector/README.md). No se entreno otra epoca ni se publico ningun modelo operativo.

Los cortes 2024-12-30 y 2025-01-06 prueban la logica de publicacion. El primero entrega exactamente el mismo paquete a F (fijo), W (afinado semanal) y C (reentrenado desde cero). En el segundo, un control con rendimiento nominal alto pero cero entradas no produce campeon elegible: W y C conservan su propio paquete; F sigue fijo. Sin ningun paquete anterior, los tres quedan no disponibles en ambos cortes, no en NOP.

Para medir paridad, sin usar las semanas externas, cada brazo recargo sus cuatro expertos y ejecuto por separado EURUSD del 2 al 16 de diciembre de 2024 (fin excluido). Cuatro GPU calcularon 48 proyecciones (4 roles x 2 historiales x 3 brazos x 2 cortes). Las salidas coincidieron exactamente con 634. Seis procesos CPU simularon una cuenta por historial y brazo, sin reinicio entre semanas. Hubo 240 observaciones y 239 decisiones por cuenta; se conservaron las huellas de acciones, operaciones y capital, no solo el retorno agregado.

| Historial | Cierres semana 1 / 2 | Saldo semana 1 / 2 (USD) | Neto sobre 10.000 USD | Drawdown maximo |
|---|---:|---:|---:|---:|
| 4 anos | 34 / 29 | 9.583,00 / 9.606,43 | -393,57 USD | 6,97 % |
| 8 anos | 8 / 3 | 9.979,18 / 9.902,86 | -97,14 USD | 1,26 % |

Ambas historias pasan paridad, con actividad y resultado economico negativo. No se compararon dos metodos de entrenamiento, ni se midio convergencia o utilidad de los reajustes semanales. [Evidencia, contratos, fechas y hashes](RESULT.json).

Reproduccion en un directorio nuevo de cada maquina, con los artefactos estrictos 633 y 634 disponibles en las mismas rutas. El script no sobreescribe resultados y no lanza entrenamientos:

```bash
DUAL_HOST=<host-con-dos-gpu> SINGLE_HOST=<host-con-una-gpu> \
  bash tools/run_role635.sh /var/tmp/role635.replay <directorio-633> <directorio-634>
```

Siguiente: enlazar y auditar D5 (registro por epoca de cuarteto, contrato, cuentas FIT/monitor, actividad, curvas, seleccion y parada). La calificacion B0 con semillas 7, 19 y 43 sigue pendiente de D1-D5.
