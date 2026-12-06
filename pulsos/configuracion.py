"""Parámetros de cada tarea, copiados de la Tabla 2 de la v1.

Lo marcado como SUPUESTO no está en el paper y se declara en el informe.
"""

SEMILLAS = list(range(20, 30))        # SUPUESTO: el paper solo nombra la semilla 29
SEMILLAS_AJUSTE = list(range(100, 110))   # separadas de las principales, como dice el paper

CONFIG = {
    "qubit_x": {
        "grape": {"iteraciones": 120, "paso": 0.2},      # SUPUESTO: elegido en SEMILLAS_AJUSTE, ver README
        "lbfgsb": {"max_iter": 80},
        "padmm": {"lam1": 0.0005, "lamtv": 0.0008, "rho": 1.0, "wc": 1.8,
                  "eta": 0.04, "internas": 6, "externas": 120},
        "warm": {"iter_grape": 25},
    },
    "qutrit_x": {
        "grape": {"iteraciones": 180, "paso": None},     # se ajusta igual que en el qubit
        "lbfgsb": {"max_iter": 120},
        "padmm": {"lam1": 0.0001, "lamtv": 0.0001, "rho": 1.0, "wc": 2.5,
                  "eta": 0.05, "internas": 8, "externas": 220},
        "warm": {"iter_grape": 40},
    },
}
