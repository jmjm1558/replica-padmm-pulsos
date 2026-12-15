"""Fila de Krotov de la Tabla I con el paquete `krotov` (Goerz et al., SciPost Phys. 7, 080, 2019).

Corre en un entorno aparte porque `krotov` 1.3 necesita QuTiP 4 y numpy < 2:
    conda create -n krotov -c conda-forge python=3.11 "qutip=4.7" "numpy<2" scipy matplotlib pip
    conda run -n krotov pip install krotov
    conda run -n krotov python krotov_fila.py

Parámetros de la v1 (Tabla 2): 40 iteraciones y lambda_a = 0.25. Mismas 10 semillas y mismo
pulso inicial que los otros métodos. SUPUESTOS que el paper no da: forma de actualización
constante (update_shape = 1), propagador exacto por tramos y sin recorte a |u| <= 4.
Las métricas se miden con las mismas funciones del repo.
"""
import sys

import krotov
import numpy as np
import qutip

from pulsos.configuracion import SEMILLAS
from pulsos.modelo import fidelidad, tarea_qubit_x
from pulsos.optimizadores import pulso_inicial
from pulsos.restricciones import exceso_banda, variacion_total
from replicar import intervalo_t

PAPER = (0.6456, 0.4102, 0.8809, 18.465, 58.2)       # F, IC 95 %, TV y exceso de la Tabla I v2
ITERACIONES = 40
LAMBDA_A = 0.25
WC = 1.8


def tramos(valores, dt):
    """Control como función del tiempo: constante en cada tramo, como el resto del repo."""
    return lambda t, args: valores[min(int(t / dt), len(valores) - 1)]


def correr_krotov(tarea, u0, forma=1):
    tlist = np.linspace(0, tarea.T, tarea.N + 1)
    H = [qutip.Qobj(tarea.H0),
         [qutip.Qobj(tarea.Hc[0]), tramos(u0[0], tarea.dt)],
         [qutip.Qobj(tarea.Hc[1]), tramos(u0[1], tarea.dt)]]
    objetivos = krotov.gate_objectives(basis_states=[qutip.basis(2, 0), qutip.basis(2, 1)],
                                       gate=qutip.Qobj(tarea.U_obj), H=H)
    opciones = {H[1][1]: dict(lambda_a=LAMBDA_A, update_shape=forma),
                H[2][1]: dict(lambda_a=LAMBDA_A, update_shape=forma)}
    res = krotov.optimize_pulses(objetivos, opciones, tlist,
                                 propagator=krotov.propagators.expm,
                                 chi_constructor=krotov.functionals.chis_sm,
                                 info_hook=None, iter_stop=ITERACIONES,
                                 store_all_pulses=True)
    return np.array(res.all_pulses[-1])          # valores por tramo, forma (2, N)


def main():
    tarea = tarea_qubit_x()
    filas = []
    for s in SEMILLAS:
        u = correr_krotov(tarea, pulso_inicial(tarea, s))
        filas.append((s, fidelidad(tarea, u), variacion_total(u), exceso_banda(u, WC, tarea.dt),
                      np.abs(u).max()))
        print(f"semilla {s:2d}: F = {filas[-1][1]:.4f}  TV = {filas[-1][2]:.3f}  "
              f"exceso = {filas[-1][3]:.2e}  max|u| = {filas[-1][4]:.2f}", flush=True)
    F, lo, hi = intervalo_t([f[1] for f in filas])
    tv = np.mean([f[2] for f in filas])
    ex = np.mean([f[3] for f in filas])
    Fp, lop, hip, tvp, exp = PAPER
    print("\n| Método | F paper | F obtenida [IC 95%] | TV paper | TV obtenida | Exceso paper | Exceso obtenido |")
    print("|---|---|---|---|---|---|---|")
    print(f"| Krotov | {Fp:.4f} [{lop:.4f}, {hip:.4f}] | {F:.4f} [{lo:.4f}, {min(hi, 1):.4f}] | "
          f"{tvp:.3f} | {tv:.3f} | {exp:.1f} | {ex:.1f} |")


if __name__ == "__main__":
    sys.exit(main())
