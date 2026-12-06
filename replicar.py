"""Replica la Tabla I de Song (arXiv:2603.13020 v2) para una tarea.

Uso:
    python replicar.py qubit_x

Corre GRAPE, L-BFGS-B, PADMM y PADMM-Warm con las 10 semillas, guarda los
pulsos en resultados/<tarea>_pulsos.npz y las métricas en resultados/<tarea>.json,
e imprime la tabla de replicación (valor del paper frente a valor obtenido).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

from pulsos.configuracion import CONFIG, SEMILLAS
from pulsos.modelo import TAREAS, fidelidad, fidelidad_completa, fuga
from pulsos.optimizadores import grape, lbfgsb, padmm, padmm_warm, pulso_inicial
from pulsos.restricciones import exceso_banda, variacion_total

# Valores reportados en la Tabla I de la v2: (fidelidad, variación total, exceso de banda)
PAPER = {
    "qubit_x": {"GRAPE": (0.7491, 1.781, 1.24e0), "L-BFGS-B": (1.0000, 2.958, 4.95e1),
                "PADMM": (0.6306, 0.748, 2.27e-30), "PADMM-Warm": (0.8741, 1.043, 2.53e-30)},
    "qutrit_x": {"GRAPE": (0.0517, 2.045, 5.09e-1), "L-BFGS-B": (0.9380, 79.184, 9.54e2),
                 "PADMM": (0.6355, 5.952, 2.68e-29), "PADMM-Warm": (0.6363, 5.977, 2.23e-29)},
}


def correr_metodos(tarea, c, u0):
    """Devuelve {método: pulso final} arrancando todos del mismo u0."""
    paso = c["grape"]["paso"]
    return {
        "GRAPE": grape(tarea, u0, c["grape"]["iteraciones"], paso),
        "L-BFGS-B": lbfgsb(tarea, u0, c["lbfgsb"]["max_iter"]),
        "PADMM": padmm(tarea, u0, **c["padmm"]),
        "PADMM-Warm": padmm_warm(tarea, u0, c["warm"]["iter_grape"], paso, **c["padmm"]),
    }


def metricas(tarea, u, wc):
    m = {"fidelidad": fidelidad(tarea, u), "tv": variacion_total(u),
         "exceso": exceso_banda(u, wc, tarea.dt)}
    if tarea.P is not None:
        m["fidelidad_completa"] = fidelidad_completa(tarea, u)
        m["fuga"] = fuga(tarea, u)
    return m


def intervalo_t(x):
    """Media e intervalo de confianza del 95% con t de Student."""
    x = np.asarray(x)
    media = x.mean()
    if len(x) < 2 or x.std() == 0:
        return media, media, media
    radio = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return media, media - radio, media + radio


def main(nombre):
    tarea = TAREAS[nombre]()
    c = CONFIG[nombre]
    wc = c["padmm"]["wc"]
    salida = Path("resultados")
    salida.mkdir(exist_ok=True)

    filas, pulsos = [], {}
    for s in SEMILLAS:
        t0 = time.time()
        for metodo, u in correr_metodos(tarea, c, pulso_inicial(tarea, s)).items():
            filas.append({"semilla": s, "metodo": metodo, **metricas(tarea, u, wc)})
            pulsos[f"{metodo}_{s}"] = u
        print(f"semilla {s} lista en {time.time() - t0:.0f} s", flush=True)

    (salida / f"{nombre}.json").write_text(json.dumps(filas, indent=1))
    np.savez(salida / f"{nombre}_pulsos.npz", **pulsos)

    print(f"\n## Replicación de la Tabla I, tarea {nombre}, {len(SEMILLAS)} semillas\n")
    print("| Método | F paper | F obtenida [IC 95%] | TV paper | TV obtenida | Exceso paper | Exceso obtenido |")
    print("|---|---|---|---|---|---|---|")
    for metodo, (Fp, TVp, Ep) in PAPER[nombre].items():
        sel = [f for f in filas if f["metodo"] == metodo]
        F, lo, hi = intervalo_t([f["fidelidad"] for f in sel])
        tv = np.mean([f["tv"] for f in sel])
        ex = np.mean([f["exceso"] for f in sel])
        print(f"| {metodo} | {Fp:.4f} | {F:.4f} [{lo:.4f}, {min(hi, 1):.4f}] | {TVp:.3f} | {tv:.3f} | {Ep:.2e} | {ex:.2e} |")

    if tarea.P is not None:
        print("\n| Método | Fuga media |\n|---|---|")
        for metodo in PAPER[nombre]:
            print(f"| {metodo} | {np.mean([f['fuga'] for f in filas if f['metodo'] == metodo]):.4f} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "qubit_x")
