"""Publish a private, portable summary only when all independent checks are present."""
import os
from pathlib import Path
import sys
from collections import Counter
from statistics import median
import pandas as pd
from tools.role644_analysis import read,ROLES


def main(snap,d):
    os.umask(0o077)
    if read(d/"complete.json")["seeds"]!=[7,19,43]:raise ValueError("incomplete analysis")
    p=read(d/"precision.json");top=read(d/"topology.json");opt=read(d/"optimizer.json")
    rank=pd.read_csv(d/"ranking_by_horizon.csv");src=read(snap/"plan.json")
    if len(rank)!=96 or set(top)!=set(p) or len(p)!=12:raise ValueError("missing diagnostics")
    out=["# H4: informe de espacio de pesos (privado)",
         "E179/E180: mismo reloj y cuatro especialistas para cada semilla. Pares adicionales: "+
         ", ".join(f"{s}: {v['current']}" for s,v in src.items())+".",
         "Las edades de los pesos se distinguen del reloj del optimizador; no se cruzo ninguna restauracion.",
         "## Ranking de las acciones","Mediana AUC por 3 semillas x 4 horizontes. No son 12 mercados independientes.",
         "|Rol|FIT|Monitor|BCE mejor que prior FIT en monitor|","|---|---:|---:|---:|"]
    for role in ROLES:
        r=rank[rank.role==role];f=r[r.split=="fit"];m=r[r.split=="monitor"]
        out.append(f"|{role}|{f.auc.median():.3f}|{m.auc.median():.3f}|{(m.bce<m.prior_bce).sum()}/12|")
    out+=["## Intervenciones por modelo",
          "Delta: media absoluta de logits en 128 ventanas fijas del monitor. Las columnas 4, mixta y 8 indican el error frente al control continuo; no son PnL. En la mixta, el cuartil de canales mas sensibles en FIT conserva 8 bits, el resto 4, excepto los protegidos sin cambio.",
          "|Semilla/rol|Delta epoca|Componente con mayor cambio aislado|Error 4 bits|Mixta|8 bits|Beta FIT|",
          "|---|---:|---|---:|---:|---:|---:|"]
    freq=Counter()
    for k in sorted(p):
        r=read(d/(k+".json"));pr=r["pairs"]["180"];mix=p[k]
        component=max(pr["groups"],key=lambda g:pr["groups"][g]["transplant_logits"]["monitor"])
        freq.update(mix["high_precision"])
        out.append(f"|{k}|{pr['full_change']['monitor']:.5f}|{component}|{mix['four'][1]:.4f}|{mix['mixed'][1]:.4f}|{mix['eight'][1]:.4f}|{r['beta']}|")
    out+=["## Topologia y resolucion",
          "Primera proyeccion por rama, comparada con su numero de entradas: "+str(sum(
              g["rank"]<g["in_width"] for r in top.values() for g in r["first"].values()))+" casos de rango deficiente.",
          "Fraccion media de varianza reconstruida en monitor a partir de 16 canales de fusion: "+
          f"{sum(r['fusion']['learned'][1] for r in top.values())/12:.3f}; con PCA lineal de rango 16 sobre FIT: "+
          f"{sum(r['fusion']['pca'][1] for r in top.values())/12:.3f}. La varianza no equivale a utilidad.",
          "Canales mas frecuentes en el cuartil de mayor sensibilidad FIT: "+str(freq.most_common(6))+".",
          "No es una prueba de Gray contra termometro, ni una ablacion de importancia. El modelo existente recibe niveles reconstruidos en sus coordenadas originales.",
          "Proporcion mediana de coordenadas entrenables sin cambio bit a bit en E179/E180: "+
          f"{median(v['unchanged'] for k,v in opt.items() if k.endswith('-180')):.6f}.",
          "## Control economico","|Semilla|Retorno FIT (%)|Monitor original (%)|Monitor editado (%)|Ordenes originales/editadas monitor|",
          "|---|---:|---:|---:|---|"]
    for s in (7,19,43):
        a=read(d/f"{s}-accounts.json")
        if not all(all(v.values()) for v in a["control_parity"].values()):raise ValueError("unmatched control")
        c=a["control"];m=a["calibrated"]["monitor"]
        out.append(f"|{s}|{c['fit']['return_pct']:.2f}|{c['monitor']['return_pct']:.2f}|{m['return_pct']:.2f}|{c['monitor']['entries']}/{m['entries']}|")
    out+=["Reconstruccion de los bancos en los dispositivos originales: FIT identico por hash; paridad del libro en FIT y monitor. Las copias shadow son solo inferencia. No se modificaron checkpoint, optimizador ni politica de 643.",
          "## Reproduccion","Ver la receta y comandos en docs/work_plan/644_weight_snapshots/README.md. Los JSON por rol guardan pesos relativos, activaciones y estadisticas; ranking_by_horizon.csv separa direccion, fase y horizonte. Las cuentas usan la duracion completa de los dos splits. Las intervenciones por componente y resolucion usan 128 ventanas espaciadas por split, no un reentrenamiento.",
          "Siguiente contraste recomendado: medir los abridores por horizonte frente al prior y a un control ordinal causal sobre el margen de oportunidad; contrastar la resolucion como unico cambio en un entrenamiento independiente. No promover una edicion ni reanudar podas a partir de estos datos."]
    (d/"INFORME.md").write_text("\n\n".join(out[:4])+"\n\n"+"\n".join(out[4:])+"\n")


if __name__=="__main__":main(*map(Path,sys.argv[1:]))
