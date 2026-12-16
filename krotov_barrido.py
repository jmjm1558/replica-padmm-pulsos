"""Uso: python krotov_barrido.py 0.02 0.05 0.1 1 4   (entorno krotov)

Barrido de lambda_a en Krotov para ver si alguna lectura da F ~ 0.65 y TV ~ 18 como el paper."""
import sys
import numpy as np
import krotov_fila as kf
from pulsos.configuracion import SEMILLAS
from pulsos.modelo import fidelidad, tarea_qubit_x
from pulsos.optimizadores import pulso_inicial
from pulsos.restricciones import exceso_banda, variacion_total

tarea = tarea_qubit_x()
for lam in [float(x) for x in sys.argv[1:]]:
    kf.LAMBDA_A = lam
    F, TV, EX = [], [], []
    for s in SEMILLAS:
        try:
            u = kf.correr_krotov(tarea, pulso_inicial(tarea, s))
            F.append(fidelidad(tarea, u)); TV.append(variacion_total(u)); EX.append(exceso_banda(u, 1.8, tarea.dt))
        except Exception as e:
            F.append(np.nan); TV.append(np.nan); EX.append(np.nan); print("error", s, e)
    print(f"lambda_a={lam}: F media={np.nanmean(F):.4f} min={np.nanmin(F):.4f}  TV={np.nanmean(TV):.3f}  exceso={np.nanmean(EX):.1f}", flush=True)
