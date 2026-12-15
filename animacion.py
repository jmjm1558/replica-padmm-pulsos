"""Animación en la esfera de Bloch: |0> -> |1> con L-BFGS-B y con PADMM-Warm, semilla 19.

Arriba, el camino del estado en la esfera; abajo, el pulso con un cursor que avanza.
Los dos métodos arrancan del mismo pulso inicial. Solo usa matplotlib (y ffmpeg para el MP4).

Uso:
    python animacion.py        # -> figuras/bloch_semilla19.gif y .mp4
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from scipy.linalg import expm

from pulsos.configuracion import CONFIG
from pulsos.modelo import SX, SY, SZ, fidelidad, tarea_qubit_x
from pulsos.optimizadores import lbfgsb, padmm_warm, pulso_inicial
from pulsos.restricciones import variacion_total

SEMILLA = 19
SUBPASOS = 6          # puntos por tramo, para que el camino se vea continuo


def camino(tarea, u):
    """Coordenadas de Bloch de |0> a lo largo del pulso, SUBPASOS por tramo."""
    psi = np.array([1, 0], dtype=complex)
    puntos = [psi]
    for k in range(tarea.N):
        H = tarea.H0 + u[0, k] * tarea.Hc[0] + u[1, k] * tarea.Hc[1]
        G = expm(-1j * tarea.dt / SUBPASOS * H)
        for _ in range(SUBPASOS):
            psi = G @ psi
            puntos.append(psi)
    return np.array([np.real([p.conj() @ S @ p for S in (SX, SY, SZ)]) for p in puntos])


def esfera(eje):
    a, b = np.mgrid[0:2 * np.pi:30j, 0:np.pi:16j]
    eje.plot_wireframe(np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b),
                       color="0.85", linewidth=0.4)
    for p, txt in [((0, 0, 1.15), "|0⟩"), ((0, 0, -1.25), "|1⟩")]:
        eje.text(*p, txt, ha="center", fontsize=11)
    eje.set_box_aspect((1, 1, 1))
    eje.set_axis_off()
    eje.view_init(elev=18, azim=-60)


def main():
    tarea = tarea_qubit_x()
    c = CONFIG["qubit_x"]
    u0 = pulso_inicial(tarea, SEMILLA)
    pulsos = {"L-BFGS-B": lbfgsb(tarea, u0, c["lbfgsb"]["max_iter"]),
              "PADMM-Warm": padmm_warm(tarea, u0, c["warm"]["iter_grape"],
                                       c["grape"]["paso"], **c["padmm"])}
    caminos = {m: camino(tarea, u) for m, u in pulsos.items()}
    n = len(next(iter(caminos.values())))
    t_fino = np.arange(n) * tarea.dt / SUBPASOS

    fig = plt.figure(figsize=(11, 6.6))
    fig.suptitle(f"Compuerta X: |0⟩ → |1⟩, mismo pulso inicial (semilla {SEMILLA})", fontsize=13)
    rejilla = fig.add_gridspec(2, 2, height_ratios=[3, 1])
    lineas, puntos, cursores = [], [], []
    for i, (metodo, u) in enumerate(pulsos.items()):
        F, tv = fidelidad(tarea, u), variacion_total(u)
        eje = fig.add_subplot(rejilla[0, i], projection="3d")
        esfera(eje)
        eje.set_title(f"{metodo}\nF = {F:.4f}   TV = {tv:.2f}", fontsize=12)
        linea, = eje.plot([], [], [], color="C3", lw=2)
        punto, = eje.plot([], [], [], "o", color="C3", ms=7)
        lineas.append(linea); puntos.append(punto)

        ejep = fig.add_subplot(rejilla[1, i])
        t = np.append(np.arange(tarea.N) * tarea.dt, tarea.T)
        ejep.step(t, np.append(u[0], u[0, -1]), where="post", label="u_x")
        ejep.step(t, np.append(u[1], u[1, -1]), where="post", label="u_y")
        ejep.set_xlim(0, tarea.T); ejep.set_ylim(-4.2, 4.2)
        ejep.set_xlabel("tiempo"); ejep.legend(loc="upper right", fontsize=8)
        cursores.append(ejep.axvline(0, color="k", lw=1))
    fig.tight_layout()

    def cuadro(j):
        for linea, punto, cursor, xyz in zip(lineas, puntos, cursores, caminos.values()):
            linea.set_data_3d(xyz[:j + 1, 0], xyz[:j + 1, 1], xyz[:j + 1, 2])
            punto.set_data_3d(xyz[j:j + 1, 0], xyz[j:j + 1, 1], xyz[j:j + 1, 2])
            cursor.set_xdata([t_fino[j]])
        return lineas + puntos + cursores

    cuadros = list(range(n)) + [n - 1] * 30          # pausa al final
    anim = FuncAnimation(fig, cuadro, frames=cuadros, blit=False)
    salida = Path("figuras"); salida.mkdir(exist_ok=True)
    nombre = salida / f"bloch_semilla{SEMILLA}"
    anim.save(f"{nombre}.gif", writer=PillowWriter(fps=24), dpi=80)
    if shutil.which("ffmpeg"):
        anim.save(f"{nombre}.mp4", writer=FFMpegWriter(fps=24, bitrate=1800), dpi=110)
    cuadro(n - 1)
    fig.savefig(f"{nombre}.png", dpi=150)     # cuadro final, para la diapositiva
    for m, u in pulsos.items():
        print(f"{m}: F = {fidelidad(tarea, u):.4f}, TV = {variacion_total(u):.3f}")
    print(f"Guardado {nombre}.gif / .mp4 / .png")


if __name__ == "__main__":
    main()
