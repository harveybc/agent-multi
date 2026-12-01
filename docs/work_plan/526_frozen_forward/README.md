# 526. Los cinco campeones congelados conservan ventaja en 2020-H1

USDJPY, incremento estacional H6. Los cinco campeones de 525 superan **tanto la persistencia (5/5) como la cabeza anterior de 523 (5/5)** al avanzar un semestre sin reajustes. El MAE medio entre cabezas fue 0,145426, frente a 0,154618 y 0,150020, respectivamente. La reducción media relativa a persistencia fue 5,95 %. Son unidades de precio del componente estacional, no precisión del precio ejecutable ni retorno.

| Modelo / orden de lotes | MAE, 1.080 orígenes emparejados | Reducción vs persistencia |
|---|---:|---:|
| Persistencia (incremento cero) | 0,154618 | referencia |
| Cabeza original 523 | 0,150020 | 2,97 % |
| 7 | 0,145436 | 5,94 % |
| 31 | 0,145502 | 5,90 % |
| 71 | 0,145404 | 5,96 % |
| 123 | 0,145384 | 5,97 % |
| 251 | 0,145405 | 5,96 % |

**La dificultad cambia con el calendario.** En marzo el MAE medio subió a 0,288713, pero el de persistencia también subió, a 0,303259. La ventaja media relativa fue 4,76 % en enero, 8,39 % en febrero, 4,80 % en marzo, 2,85 % en abril, 0,62 % en mayo y 15,45 % en junio. Cada cabeza superó a persistencia en cada mes; no significa que ganara en cada semana u origen. El ahorro medio absoluto frente a persistencia fue 0,009192 (IC descriptivo semanal 95 % [0,002903; 0,015588]); frente a la cabeza anterior fue 0,004594 [0,000770; 0,008330]. Se remuestrearon 26 grupos semanales, no cinco semillas como si fueran cinco series de mercado. Se promediaron pérdidas, no pronósticos.

**Cobertura y paridad.** De 1.875 filas del paquete de sesión en el semestre, 1.236 tuvieron ventana admisible de 66 entradas y recibieron pronóstico. De ellas, 156 no tenían etiqueta finita ni timestamp de destino a seis horas en el calendario del paquete: viernes 04–09 UTC, 26 veces cada hora. Se conservan sus señales; no se imputó ni calificó una etiqueta. Ninguna quedó excluida por madurar fuera del semestre. Antes de medir 2020, las cinco cabezas reprodujeron exactamente sus predicciones de 525 en 1.104 + 1.080 orígenes de 2019. Parámetros y buffers de encoder, cabezas y escalas congelados; cero entrenamiento.

**Decisión.** La cabeza sobre el encoder compacto supera el control en este semestre posterior al ajuste y a la selección, aunque el proyecto ya había usado este tramo para otras preguntas. No elegir semilla por 2020, no reenviar 2020-H1 al selector y no abrir la regla de trading rechazada. Para volver al floating, el control útil es medir la repetibilidad de la **decisión de ablación** en 2019: misma característica, mismos orígenes y órdenes de lote emparejados, incluyendo el efecto nulo de una máscara que no cambia nada. El MAE de un modelo completo no establece que el ranking de las ablaciones sea estable.

[Protocolo previo](PROTOCOL.md) (8e29f46e), [métricas](summary.csv), [detalle mensual](months.csv), [hashes, cobertura, paridad e intervalos](audit.json), [señales por origen](signals.csv.gz), [filas evaluadas](evaluated.csv.gz).

Reproducción CPU con el entorno de 525: `python -m tools.role526_frozen_forward SRC509 DATA_NPZ JOBS509 MODELS512 EXPORT523 HEADS525 OUT`. Verificar archivos con `python -m pytest -q tests/test_role526_forward_receipt.py`.
