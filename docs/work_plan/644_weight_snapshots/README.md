# Diagnostico 644: mismo modelo, mismo reloj, diferentes pesos

Solo lectura sobre 643. Comparar E179/E180 en todas las semillas y el par prospectivo en cada semilla aun activa. Para una semilla terminada no inventar otra epoca. Verificar cada snapshot contra el recibo confirmado. Si el padre de la segunda actualizacion no es la primera epoca, no atribuir la diferencia al gradiente de una epoca.

| Pregunta | Prueba predeclarada | Limite |
|---|---|---|
| Donde cambian los pesos? | Norma relativa y absoluta por extractor, fusion, atencion, bloque de nucleo y cabezal, tanto A/B como inicial/B. Separar buffers de parametros. Trasplantar un componente de B a una copia de A y medir logits en ventanas fijas de FIT y monitor. | No sumar efectos no lineales; no comparar coordenadas entre inicializaciones independientes. |
| Que ve la red? | Ventanas normalizadas autenticas, distribuciones de FIT y monitor, cardinalidad, variacion entre slots y rango fuera de FIT. Valores singulares de las proyecciones por grupo y rango efectivo de activaciones sobre ventanas fijas. | El rango algebraico de pesos no mide por si solo la informacion util para operar. |
| Que se pierde al discretizar? | Cuantiles y niveles reconstruidos solo con FIT; probar resolucion de 4 y 8 bits, preservando relojes y canales discretos. Medir distorsion y cambio en logits. | Diagnostico de resolucion, no entrenamiento de un extractor de bits ni prueba de superioridad de Gray. |
| Se puede intervenir el modelo sin tocar al campeon? | Ajustar una unica temperatura por rol minimizando BCE en FIT, incluir identidad. Multiplicar la ultima matriz y su sesgo por el coeficiente. Verificar en las salidas del modelo; evaluar los cuatro cambios juntos en el simulador historico con costes y ambos libros. | No escoger con el monitor ni promover; la misma etiqueta de signo puede tener magnitudes monetarias muy distintas. |
| Control | La copia sin editar debe reproducir curvas/clasificacion archivadas y libro de acciones original; registrar o rechazar discrepancias CPU/GPU antes de atribuir mejoras. | Ni la inspeccion ni un mejor retorno puntual demuestran convergencia. |

Ejecucion en un directorio privado por contraste (Python del entorno 643; `PYTHONPATH=.:tools`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, CPU salvo la reproyeccion nativa):

```bash
python -m tools.role644_snapshots "$campaign" "$snap"
bash tools/run_role644_device.sh "$native" "$snap" "$secondary_host"
python -m tools.role644_analysis "$snap" "$native" "$out"
python -m tools.role644_topology "$snap" "$out/topology.json"
python -m tools.role644_precision "$snap" "$out/precision.json"
python -m tools.role644_optimizer "$snap" "$out/optimizer.json"
python -m tools.role644_readout "$snap" "$native" "$out"
python -m tools.role644_report "$snap" "$out"
```

La primera repeticion economica en CPU no supero el control de BCE para uno de los abridores. No se ajusto la tolerancia. Se repitio la proyeccion en el hardware correspondiente y se verificaron las huellas de los logits de FIT y la identidad de las cuentas. Las conclusiones de resolucion y trasplante se refieren a contrastes CPU contra CPU; la calibracion economica usa las proyecciones nativas. El archivo privado INFORME.md contiene el contraste completo sin seleccionar el mejor caso.
