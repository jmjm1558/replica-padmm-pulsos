"""Figuras del informe, a partir de lo que guardan replicar.py y aporte.py.

Uso:
    python figuras.py      # escribe figuras/*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pulsos.configuracion import CONFIG
from pulsos.modelo import tarea_qubit_x
from pulsos.restricciones import frecuencias
from replicar import PAPER

METODOS = ["GRAPE", "L-BFGS-B", "PADMM", "PADMM-Warm"]
COLOR = dict(zip(METODOS, ["#257de0", "#f47230", "#00b894", "#f2a600"]))   # orden fijo
TEXTO, GRIS = "#1f1f1f", "#8a8a8a"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRIS, "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO, "ytick.color": TEXTO, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


def figura_replicacion(filas, salida):
    """Fidelidad y variación total por método: cada semilla, la media obtenida y el valor del paper."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    rng = np.random.default_rng(0)
    for i, m in enumerate(METODOS):
        F = np.array([f["fidelidad"] for f in filas if f["metodo"] == m])
        TV = np.array([f["tv"] for f in filas if f["metodo"] == m])
        x = i + rng.uniform(-0.12, 0.12, len(F))
        for ax, y, paper in ((a, F, PAPER["qubit_x"][m][0]), (b, TV, PAPER["qubit_x"][m][1])):
            ax.scatter(x, y, s=18, color=COLOR[m], alpha=0.45, linewidths=0)
            ax.scatter([i], [y.mean()], s=70, color=COLOR[m], edgecolors="white", linewidths=1.5,
                       zorder=3, label="Media obtenida" if i == 0 else None)
            ax.scatter([i + 0.3], [paper], s=70, marker="D", facecolors="none",
                       edgecolors=TEXTO, linewidths=1.2, zorder=3,
                       label="Paper (Tabla I)" if i == 0 else None)
    for ax, titulo in ((a, "a) Fidelidad"), (b, "b) Variación total")):
        ax.set_xticks(range(len(METODOS)), METODOS)
        ax.set_title(titulo, loc="left", color=TEXTO)
    a.set_ylim(-0.03, 1.05)
    a.set_ylabel("F")
    b.set_yscale("log")
    b.set_ylabel("TV (escala log)")
    a.legend(loc="lower left", fontsize=8)
    fig.suptitle("Replicación de la compuerta X en un qubit, 10 semillas (puntos claros = cada semilla)",
                 fontsize=10, color=TEXTO)
    fig.savefig(salida)
    plt.close(fig)


def figura_pulsos(pulsos, salida, semilla=7):
    """Pulso de L-BFGS-B contra PADMM-Warm para una semilla, en el tiempo y en frecuencia."""
    tarea = tarea_qubit_x()
    wc = CONFIG["qubit_x"]["padmm"]["wc"]
    t = (np.arange(tarea.N) + 0.5) * tarea.dt
    w = frecuencias(tarea.N, tarea.dt)
    fig, ejes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for m in ("L-BFGS-B", "PADMM-Warm"):
        u = pulsos[f"{m}_{semilla}"]
        for canal, ax in enumerate(ejes[:2]):
            ax.step(t, u[canal], where="mid", color=COLOR[m], linewidth=2, label=m)
        ejes[2].plot(w, np.abs(np.fft.rfft(u[0])) + 1e-16, "o-", color=COLOR[m],
                     markersize=4, linewidth=1.5, label=m)
    ejes[0].set_title("a) Canal x, u_x(t)", loc="left", color=TEXTO)
    ejes[1].set_title("b) Canal y, u_y(t)", loc="left", color=TEXTO)
    ejes[2].set_title("c) Espectro del canal x", loc="left", color=TEXTO)
    for ax in ejes[:2]:
        ax.set_xlabel("tiempo")
    ejes[0].set_ylabel("amplitud")
    ejes[2].axvline(wc, color=GRIS, linestyle="--", linewidth=1)
    ejes[2].text(wc, 1e-12, f" corte wc = {wc}", color=TEXTO, fontsize=8)
    ejes[2].set_yscale("log")
    ejes[2].set_xlabel("frecuencia (ciclos por unidad de tiempo)")
    ejes[2].set_ylabel("|ũ| (escala log)")
    ejes[0].legend(fontsize=8)
    fig.suptitle(f"Pulsos de la semilla {semilla}", fontsize=10, color=TEXTO)
    fig.savefig(salida)
    plt.close(fig)


def figura_aporte(filas, referencia, salida):
    """Aporte: mediana de la fidelidad contra el corte, y fidelidad contra variación total."""
    cortes = sorted({f["wc"] for f in filas})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for m in ("PADMM", "PADMM-Warm"):
        F = [np.array([f["fidelidad"] for f in filas if f["wc"] == wc and f["metodo"] == m]) for wc in cortes]
        TV = [np.median([f["tv"] for f in filas if f["wc"] == wc and f["metodo"] == m]) for wc in cortes]
        med = [np.median(x) for x in F]
        a.plot(cortes, med, "o-", color=COLOR[m], linewidth=2, markersize=6, label=m)
        a.fill_between(cortes, [np.percentile(x, 25) for x in F], [np.percentile(x, 75) for x in F],
                       color=COLOR[m], alpha=0.15, linewidth=0)
        b.scatter(TV, med, s=40, color=COLOR[m], edgecolors="white", linewidths=1, zorder=3, label=m)
        for wc, x, y in zip(cortes, TV, med):
            if wc in (0.1, 0.3, 1.8, 4.2):
                b.annotate(f"wc={wc:g}", (x, y), textcoords="offset points", xytext=(5, -12),
                           fontsize=7, color=TEXTO)
    Fl = [f["fidelidad"] for f in referencia if f["metodo"] == "L-BFGS-B"]
    TVl = [f["tv"] for f in referencia if f["metodo"] == "L-BFGS-B"]
    b.scatter([np.median(TVl)], [np.median(Fl)], s=40, color=COLOR["L-BFGS-B"], edgecolors="white",
              linewidths=1, zorder=3, label="L-BFGS-B (sin restricciones)")
    a.set_xscale("log")
    a.set_xlabel("corte wc (escala log)")
    a.set_ylabel("F, mediana de 10 semillas")
    a.set_title("a) Fidelidad contra corte (banda: cuartiles 25 a 75)", loc="left", color=TEXTO, fontsize=9)
    b.set_xlabel("variación total, mediana")
    b.set_title("b) Fidelidad contra suavidad", loc="left", color=TEXTO, fontsize=9)
    a.legend(loc="lower right", fontsize=8)
    b.legend(loc="lower right", fontsize=8)
    fig.savefig(salida)
    plt.close(fig)


def main():
    r = Path("resultados")
    d = Path("figuras")
    d.mkdir(exist_ok=True)
    figura_replicacion(json.loads((r / "qubit_x.json").read_text()), d / "replicacion.png")
    figura_pulsos(np.load(r / "qubit_x_pulsos.npz"), d / "pulsos_semilla7.png")
    figura_aporte(json.loads((r / "aporte_wc.json").read_text()),
                  json.loads((r / "qubit_x.json").read_text()), d / "aporte_wc.png")
    print("figuras escritas en", d)


if __name__ == "__main__":
    main()
