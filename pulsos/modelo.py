"""Modelo físico: Hamiltonianos, evolución por tramos, fidelidad y su gradiente.

Ecuaciones (1) a (5) de Song, arXiv:2603.13020 v2. Los números de cada tarea
salen de la Tabla 1 de la v1, porque la v2 no los trae.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, expm_frechet

# Matrices de Pauli
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)


@dataclass
class Tarea:
    """Todo lo que define un problema de control."""
    nombre: str
    H0: np.ndarray          # Hamiltoniano de deriva (siempre encendido)
    Hc: list                # Hamiltonianos de control, uno por canal
    U_obj: np.ndarray       # compuerta que se quiere lograr
    T: float                # duración total del pulso
    N: int                  # número de tramos
    u_max: float            # cota de amplitud |u| <= u_max
    escala_inicial: float   # tamaño del pulso aleatorio de arranque
    P: np.ndarray = None    # si no es None, se mide la fidelidad solo en este subespacio

    @property
    def dt(self):
        return self.T / self.N

    @property
    def M(self):
        return len(self.Hc)


def tarea_qubit_x():
    """Compuerta X en un qubit. Ec. (6) y Tabla 1 de la v1."""
    w = 0.2
    return Tarea("qubit_x", H0=w / 2 * SZ, Hc=[SX / 2, SY / 2], U_obj=SX,
                 T=4.80, N=40, u_max=4.00, escala_inicial=0.020)


def tarea_qutrit_x():
    """Compuerta X en el subespacio {|0>,|1>} de un qutrit. Ec. (7) y Tabla 1 de la v1."""
    w01, alfa = 1.0, -0.22
    H0 = np.diag([0.0, w01, 2 * w01 + alfa]).astype(complex)
    a = np.diag([1.0, np.sqrt(2)], k=1).astype(complex)   # operador de bajada, razón 1 : raiz(2)
    Hx = (a + a.conj().T) / 2
    Hy = 1j * (a.conj().T - a) / 2
    U_obj = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=complex)
    P = np.eye(3, 2, dtype=complex)                        # columnas |0> y |1>
    return Tarea("qutrit_x", H0=H0, Hc=[Hx, Hy], U_obj=U_obj,
                 T=4.80, N=60, u_max=2.80, escala_inicial=0.015, P=P)


TAREAS = {"qubit_x": tarea_qubit_x, "qutrit_x": tarea_qutrit_x}


def generador(tarea, u, k):
    """A_k = -i dt (H0 + sum_m u_m[k] H_m). La compuerta del tramo k es exp(A_k)."""
    H = tarea.H0 + sum(u[m, k] * tarea.Hc[m] for m in range(tarea.M))
    return -1j * tarea.dt * H


def evolucion(tarea, u):
    """Operador de evolución final U_N = G_N ... G_2 G_1. Ec. (2)."""
    U = np.eye(tarea.H0.shape[0], dtype=complex)
    for k in range(tarea.N):
        U = expm(generador(tarea, u, k)) @ U
    return U


def _objetivo(tarea):
    """Devuelve (W, d) tales que F = |Tr(W U)|^2 / d^2.

    Espacio completo: W = U_obj^dagger, d = dimensión. Ec. (3).
    Subespacio: Tr(U_obj,c^dagger P^dagger U P) = Tr(P U_obj,c^dagger P^dagger U). Ec. (4).
    """
    if tarea.P is None:
        return tarea.U_obj.conj().T, tarea.U_obj.shape[0]
    P = tarea.P
    U_obj_c = P.conj().T @ tarea.U_obj @ P
    return P @ U_obj_c.conj().T @ P.conj().T, P.shape[1]


def fidelidad(tarea, u):
    W, d = _objetivo(tarea)
    return abs(np.trace(W @ evolucion(tarea, u))) ** 2 / d ** 2


def fidelidad_completa(tarea, u):
    """Fidelidad en todo el espacio, aunque la tarea tenga subespacio."""
    d = tarea.U_obj.shape[0]
    return abs(np.trace(tarea.U_obj.conj().T @ evolucion(tarea, u))) ** 2 / d ** 2


def fuga(tarea, u):
    """L = 1 - Tr(Uc^dagger Uc)/2: población que se escapa al nivel |2>. Ec. (5)."""
    P = tarea.P
    Uc = P.conj().T @ evolucion(tarea, u) @ P
    return 1 - np.real(np.trace(Uc.conj().T @ Uc)) / P.shape[1]


def costo_y_gradiente(tarea, u):
    """J = 1 - F y su gradiente exacto respecto a cada u_m[k].

    La derivada de U_N respecto a u_m[k] es
        dU_N = (G_N ... G_{k+1}) dG_k (G_{k-1} ... G_1),
    donde dG_k es la derivada de la exponencial de matriz en la dirección
    -i dt H_m (derivada de Fréchet, como dice la v2).
    """
    W, d = _objetivo(tarea)
    dim = tarea.H0.shape[0]
    N, M = tarea.N, tarea.M

    A = [generador(tarea, u, k) for k in range(N)]
    G = [expm(a) for a in A]

    # adelante[k] = G_{k-1} ... G_0 (lo que ya pasó antes del tramo k)
    adelante = [np.eye(dim, dtype=complex)]
    for k in range(N):
        adelante.append(G[k] @ adelante[-1])
    U = adelante[-1]

    # atras[k] = G_{N-1} ... G_{k+1} (lo que falta después del tramo k)
    atras = [None] * N
    B = np.eye(dim, dtype=complex)
    for k in range(N - 1, -1, -1):
        atras[k] = B
        B = B @ G[k]

    g = np.trace(W @ U)
    F = abs(g) ** 2 / d ** 2

    grad = np.zeros((M, N))
    for k in range(N):
        C = adelante[k] @ W @ atras[k]          # Tr(W B dG X) = Tr(X W B dG)
        for m in range(M):
            E = -1j * tarea.dt * tarea.Hc[m]
            dG = expm_frechet(A[k], E, compute_expm=False)
            dg = np.trace(C @ dG)
            grad[m, k] = -2 * np.real(np.conj(g) * dg) / d ** 2
    return 1 - F, grad
