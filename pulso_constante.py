"""Por qué el corte wc = 0.5 (pulso constante) se queda en F ~ 0.89.

Con u_x constante el qubit gira alrededor de un eje fijo inclinado por la deriva
0.2 sigma_z. Para la rotación de pi (amplitud mínima) la inclinación es ~18 grados
y F = cos^2 ~ 0.91. Girando más rápido (3 pi, 5 pi) la deriva pesa menos y F sube:
el techo de 0.89 no es físico, es el óptimo local de menor amplitud.

Uso:
    python pulso_constante.py
"""
import numpy as np

from pulsos.modelo import tarea_qubit_x, fidelidad


def main():
    tarea = tarea_qubit_x()
    w = 0.2
    print("| Rotación | u_x | Inclinación del eje | F teórica | F simulada |")
    print("|---|---|---|---|---|")
    for n in (1, 3, 5):
        Omega = n * np.pi / tarea.T               # frecuencia de giro para n*pi en T
        ux = np.sqrt(Omega ** 2 - w ** 2)
        inclinacion = np.degrees(np.arcsin(w / Omega))
        u = np.zeros((tarea.M, tarea.N))
        u[0] = ux
        print(f"| {n} pi | {ux:.3f} | {inclinacion:.1f} grados | "
              f"{np.cos(np.radians(inclinacion)) ** 2:.4f} | {fidelidad(tarea, u):.4f} |")


if __name__ == "__main__":
    main()
