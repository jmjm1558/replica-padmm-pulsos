"""Aporte propio: cuánta fidelidad cuesta exigir un pulso con menos ancho de banda.

Se repite PADMM y PADMM-Warm con las 10 semillas para varios cortes wc.
Las frecuencias que existen con T = 4.8 son múltiplos de 1/T = 0.208 ciclos por
unidad de tiempo, así que cada wc deja pasar un número entero de armónicos.

Uso:
    python aporte.py
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pulsos.configuracion import CONFIG, SEMILLAS
from pulsos.modelo import tarea_qubit_x, fidelidad
from pulsos.optimizadores import padmm, padmm_warm, pulso_inicial
from pulsos.restricciones import frecuencias, variacion_total
from replicar import intervalo_t

# 0.1 deja solo la componente constante; 1.8 es el corte del paper (8 armónicos);
# 4.2 deja pasar todo (Nyquist = 1 / (2 dt) = 4.17).
CORTES = [0.1, 0.3, 0.5, 0.7, 0.9, 1.3, 1.8, 4.2]


def correr(wc, semilla):
    tarea = tarea_qubit_x()
    c = CONFIG["qubit_x"]
    kw = {**c["padmm"], "wc": wc}
    u0 = pulso_inicial(tarea, semilla)
    resultado = {}
    for metodo, u in [("PADMM", padmm(tarea, u0, **kw)),
                      ("PADMM-Warm", padmm_warm(tarea, u0, c["warm"]["iter_grape"],
                                                c["grape"]["paso"], **kw))]:
        resultado[metodo] = {"wc": wc, "semilla": semilla, "metodo": metodo,
                             "fidelidad": fidelidad(tarea, u), "tv": variacion_total(u)}
    return resultado


def main():
    tarea = tarea_qubit_x()
    w = frecuencias(tarea.N, tarea.dt)
    trabajos = [(wc, s) for wc in CORTES for s in SEMILLAS]

    t0 = time.time()
    with ProcessPoolExecutor() as pool:
        salidas = list(pool.map(correr, *zip(*trabajos)))
    print(f"{len(trabajos)} corridas en {time.time() - t0:.0f} s")

    filas = [fila for r in salidas for fila in r.values()]
    Path("resultados").mkdir(exist_ok=True)
    Path("resultados/aporte_wc.json").write_text(json.dumps(filas, indent=1))

    lineas = ["## Aporte: barrido del corte de frecuencia, 10 semillas", "",
              "| wc | Armónicos que pasan | Método | F mediana | F media [IC 95%] | TV mediana |",
              "|---|---|---|---|---|---|"]
    for wc in CORTES:
        armonicos = int(np.sum(w <= wc)) - 1     # sin contar la componente constante
        for metodo in ("PADMM", "PADMM-Warm"):
            sel = [f for f in filas if f["wc"] == wc and f["metodo"] == metodo]
            F, lo, hi = intervalo_t([f["fidelidad"] for f in sel])
            mediana = np.median([f["fidelidad"] for f in sel])
            tv = np.median([f["tv"] for f in sel])
            lineas.append(f"| {wc} | {armonicos} | {metodo} | {mediana:.4f} | {F:.4f} [{lo:.4f}, {min(hi, 1):.4f}] | {tv:.3f} |")
    tabla = "\n".join(lineas)
    Path("resultados/aporte_tabla.md").write_text(tabla + "\n")
    print("\n" + tabla)


if __name__ == "__main__":
    main()
