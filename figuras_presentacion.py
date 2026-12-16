"""Figuras extra para la presentación, a partir de lo que ya guarda replicar.py.

Uso:
    python figuras_presentacion.py      # escribe figuras/pres_*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from animacion import camino, esfera
from figuras import COLOR, GRIS, METODOS, TEXTO
from pulsos.configuracion import CONFIG
from pulsos.modelo import fidelidad, tarea_qubit_x
from pulsos.restricciones import proyectar_banda, umbral_suave, variacion_total
from replicar import PAPER

ACENTO = "#1D4E89"


def figura_bloch(pulsos, salida, semilla=7):
    """Camino de |0> a |1> con el pulso de PADMM-Warm: la compuerta X vista como giro."""
    tarea = tarea_qubit_x()
    u = pulsos[f"PADMM-Warm_{semilla}"]
    xyz = camino(tarea, u)
    fig = plt.figure(figsize=(4.2, 4.2))
    eje = fig.add_subplot(projection="3d")
    esfera(eje)
    eje.plot(*xyz.T, color=COLOR["PADMM-Warm"], lw=2.5)
    eje.plot(*xyz[0], "o", color=ACENTO, ms=8)
    eje.plot(*xyz[-1], "o", color="#c0392b", ms=8)
    eje.quiver(0, 0, 0, 1.3, 0, 0, color=GRIS, lw=1, arrow_length_ratio=0.08)
    eje.text(1.45, 0, 0, "x", color=GRIS)
    eje.set_title(f"PADMM-Warm, semilla {semilla}: F = {fidelidad(tarea, u):.4f}",
                  fontsize=10, color=TEXTO)
    fig.savefig(salida, bbox_inches="tight", dpi=200)
    plt.close(fig)


def figura_compromiso(filas, salida):
    """Fidelidad media contra variación total media: el compromiso de la Tabla I."""
    fig, ax = plt.subplots(figsize=(5.2, 3.9), layout="constrained")
    for m in METODOS:
        F = np.array([f["fidelidad"] for f in filas if f["metodo"] == m])
        TV = np.array([f["tv"] for f in filas if f["metodo"] == m])
        ax.scatter(TV, F, s=22, color=COLOR[m], alpha=0.3, linewidths=0)
        ax.scatter(TV.mean(), F.mean(), s=160, color=COLOR[m], edgecolors="white",
                   linewidths=1.8, zorder=3, label=m)
        pF, pTV = PAPER["qubit_x"][m][0], PAPER["qubit_x"][m][1]
        ax.scatter(pTV, pF, s=160, marker="D", facecolors="none", edgecolors=TEXTO,
                   linewidths=1.1, zorder=4)
    ax.scatter([], [], s=80, marker="D", facecolors="none", edgecolors=TEXTO, label="Paper")
    ax.set_xscale("log")
    ax.set_xlabel("Variación total (log): más saltos →")
    ax.set_ylabel("Fidelidad F")
    ax.set_ylim(-0.04, 1.06)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Medias: círculos (nuestro) y rombos (paper) coinciden",
                 fontsize=9, color=TEXTO, loc="left")
    fig.savefig(salida, dpi=200, bbox_inches="tight")
    plt.close(fig)


def figura_reglas(salida):
    """Qué le hace cada regla a un pulso de ejemplo (ilustrativo, no es un resultado)."""
    tarea = tarea_qubit_x()
    t = (np.arange(tarea.N) + 0.5) * tarea.dt
    rng = np.random.default_rng(1)
    u = (2.4 * np.sin(np.pi * t / tarea.T) + rng.normal(0, 0.45, tarea.N))[None, :]
    escalones = np.repeat(u[0].reshape(5, -1).mean(axis=1), tarea.N // 5)[None, :]
    tope, wc = 1.8, 0.6
    paneles = [
        ("Poca amplitud (L1)", umbral_suave(u, 0.8), "lo chico se va a 0"),
        ("Pocos saltos (TV)", escalones,
         f"TV {variacion_total(u):.1f} → {variacion_total(escalones):.1f}"),
        ("Amplitud máxima (caja)", np.clip(u, -tope, tope), "se recorta al tope"),
        ("Banda limitada (Fourier)", proyectar_banda(u, wc, tarea.dt), "sin frecuencias altas"),
    ]
    fig, ejes = plt.subplots(2, 2, figsize=(6.4, 3.9), layout="constrained",
                             sharex=True, sharey=True)
    for ax, (titulo, v, nota) in zip(ejes.flat, paneles):
        ax.step(t, u[0], where="mid", color=GRIS, lw=1.2, label="pulso de ejemplo")
        ax.step(t, v[0], where="mid", color=COLOR["PADMM-Warm"], lw=2.2, label="con la regla")
        if titulo.startswith("Amplitud"):
            ax.axhline(tope, color=TEXTO, ls="--", lw=0.8)
        ax.set_title(titulo, fontsize=9, color=TEXTO, loc="left")
        ax.text(0.98, 0.06, nota, transform=ax.transAxes, ha="right", fontsize=8, color=TEXTO)
    for ax in ejes[1]:
        ax.set_xlabel("tiempo")
    ejes[0, 0].legend(fontsize=7, loc="upper left")
    fig.savefig(salida, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    filas = json.load(open("resultados/qubit_x.json"))
    pulsos = np.load("resultados/qubit_x_pulsos.npz")
    figura_bloch(pulsos, "figuras/pres_bloch_x.png")
    figura_compromiso(filas, "figuras/pres_compromiso.png")
    figura_reglas("figuras/pres_reglas.png")


if __name__ == "__main__":
    main()
