"""Parámetros de cada tarea, copiados de la Tabla 2 de la v1.

Lo marcado como SUPUESTO no está en el paper y se declara en el informe.
"""

SEMILLAS = [3, 7, 11, 19, 23, 29, 31, 37, 41, 43]   # las del autor (v1, sección 3); el generador es SUPUESTO
SEMILLAS_AJUSTE = list(range(100, 110))   # separadas de las principales, como dice el paper

CONFIG = {
    "qubit_x": {
        "grape": {"iteraciones": 120, "paso": 0.2},      # SUPUESTO: elegido en SEMILLAS_AJUSTE, ver README
        "lbfgsb": {"max_iter": 80},
        "padmm": {"lam1": 0.0005, "lamtv": 0.0008, "rho": 1.0, "wc": 1.8,
                  "eta": 0.04, "internas": 6, "externas": 120},
        "warm": {"iter_grape": 25},
    },
}
