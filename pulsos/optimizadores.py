"""Los optimizadores que compara el paper: GRAPE, L-BFGS-B, PADMM y PADMM-Warm.

Krotov no está: el paper usa el paquete `krotov`, que depende de QuTiP. Se
declara como omisión en el informe.
"""
import numpy as np
from scipy.optimize import minimize

from .modelo import costo_y_gradiente
from .restricciones import (diferencia, diferencia_T, proyectar_admisible,
                            proyectar_banda, proyectar_caja, umbral_suave)


def pulso_inicial(tarea, semilla):
    """Pulso aleatorio pequeño, con ruido gaussiano. Todos los métodos arrancan del mismo.

    El paper dice "the same Gaussian pulse" y da la escala (Tabla 1 de la v1),
    pero no la forma exacta. Esta es la elección declarada.
    """
    rng = np.random.default_rng(semilla)
    return tarea.escala_inicial * rng.standard_normal((tarea.M, tarea.N))


def grape(tarea, u0, iteraciones, paso):
    """Descenso de gradiente simple con la cota de amplitud."""
    u = u0.copy()
    for _ in range(iteraciones):
        _, g = costo_y_gradiente(tarea, u)
        u = proyectar_caja(u - paso * g, tarea.u_max)
    return u


def lbfgsb(tarea, u0, max_iter):
    """Cuasi-Newton de SciPy con la cota de amplitud y sin ninguna otra restricción."""
    forma = u0.shape

    def f(x):
        J, g = costo_y_gradiente(tarea, x.reshape(forma))
        return J, g.ravel()

    res = minimize(f, u0.ravel(), jac=True, method="L-BFGS-B",
                   bounds=[(-tarea.u_max, tarea.u_max)] * u0.size,
                   options={"maxiter": max_iter})
    return res.x.reshape(forma)


def padmm(tarea, u0, lam1, lamtv, rho, wc, eta, internas, externas):
    """ADMM proximal inexacto. Ecuaciones (10) a (17) de la v1.

    Problema: min J(u) + lam1 ||u||_1 + lamtv ||Du||_1, con u en la caja y en la banda.
    Se separan tres copias: z1 = u (escasez), z2 = Du (suavidad), z3 = u (banda).
    """
    u = u0.copy()
    z1, z2, z3 = u.copy(), diferencia(u), proyectar_banda(u, wc, tarea.dt)
    y1, y2, y3 = np.zeros_like(z1), np.zeros_like(z2), np.zeros_like(z3)

    for _ in range(externas):
        # 1. Pocos pasos de gradiente sobre u (por eso es "inexacto"). Ec. (12) y (13).
        for _ in range(internas):
            _, gJ = costo_y_gradiente(tarea, u)
            g = (gJ + rho * (u - z1 + y1)
                 + rho * diferencia_T(diferencia(u) - z2 + y2)
                 + rho * (u - z3 + y3))
            u = proyectar_caja(u - eta * g, tarea.u_max)

        # 2. Cada copia se actualiza con su operador proximal. Ec. (14) a (16).
        Du = diferencia(u)
        z1 = umbral_suave(u + y1, lam1 / rho)
        z2 = umbral_suave(Du + y2, lamtv / rho)
        z3 = proyectar_banda(u + y3, wc, tarea.dt)

        # 3. Variables duales: acumulan cuánto se separa u de cada copia. Ec. (17).
        y1 += u - z1
        y2 += Du - z2
        y3 += u - z3

    # El pulso que se reporta es el que cumple caja y banda a la vez.
    return proyectar_admisible(u, tarea.u_max, wc, tarea.dt)


def padmm_warm(tarea, u0, iter_grape, paso_grape, **kw):
    """Unas iteraciones de GRAPE para acercarse y luego PADMM."""
    return padmm(tarea, grape(tarea, u0, iter_grape, paso_grape), **kw)
