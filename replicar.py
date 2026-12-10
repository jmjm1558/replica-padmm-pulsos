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
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

from pulsos.configuracion import CONFIG, SEMILLAS
from pulsos.modelo import TAREAS, fidelidad
from pulsos.optimizadores import grape, lbfgsb, padmm, padmm_warm, pulso_inicial
from pulsos.restricciones import exceso_banda, variacion_total

# Valores reportados en la Tabla I de la v2: (fidelidad, variación total, exceso de banda)
PAPER = {
    "qubit_x": {"GRAPE": (0.7491, 1.781, 1.24e0), "L-BFGS-B": (1.0000, 2.958, 4.95e1),
                "PADMM": (0.6306, 0.748, 2.27e-30), "PADMM-Warm": (0.8741, 1.043, 2.53e-30)},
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


def correr_semilla(nombre, semilla):
    tarea = TAREAS[nombre]()
    return correr_metodos(tarea, CONFIG[nombre], pulso_inicial(tarea, semilla))


def metricas(tarea, u, wc):
    return {"fidelidad": fidelidad(tarea, u), "tv": variacion_total(u),
            "exceso": exceso_banda(u, wc, tarea.dt)}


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

    # Cada semilla es independiente: se corren en paralelo, el resultado no cambia.
    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        por_semilla = list(pool.map(correr_semilla, [nombre] * len(SEMILLAS), SEMILLAS))
    print(f"{len(SEMILLAS)} semillas en {time.time() - t0:.0f} s")

    filas, pulsos = [], {}
    for s, resultado in zip(SEMILLAS, por_semilla):
        for metodo, u in resultado.items():
            filas.append({"semilla": s, "metodo": metodo, **metricas(tarea, u, wc)})
            pulsos[f"{metodo}_{s}"] = u

    (salida / f"{nombre}.json").write_text(json.dumps(filas, indent=1))
    np.savez(salida / f"{nombre}_pulsos.npz", **pulsos)

    lineas = [f"## Replicación de la Tabla I, tarea {nombre}, {len(SEMILLAS)} semillas", "",
              "| Método | F paper | F obtenida [IC 95%] | TV paper | TV obtenida | Exceso paper | Exceso obtenido |",
              "|---|---|---|---|---|---|---|"]
    for metodo, (Fp, TVp, Ep) in PAPER[nombre].items():
        sel = [f for f in filas if f["metodo"] == metodo]
        F, lo, hi = intervalo_t([f["fidelidad"] for f in sel])
        tv = np.mean([f["tv"] for f in sel])
        ex = np.mean([f["exceso"] for f in sel])
        lineas.append(f"| {metodo} | {Fp:.4f} | {F:.4f} [{lo:.4f}, {min(hi, 1):.4f}] | {TVp:.3f} | {tv:.3f} | {Ep:.2e} | {ex:.2e} |")
    tabla = "\n".join(lineas)
    (salida / f"{nombre}_tabla.md").write_text(tabla + "\n")
    print("\n" + tabla)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "qubit_x")
