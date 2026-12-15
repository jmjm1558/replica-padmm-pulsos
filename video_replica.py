"""Graba la réplica en video: corre replicar.py de verdad y reproduce su salida al tiempo real.

Sirve de respaldo para la exposición si correrlo en vivo tarda o falla. Cada línea aparece
en el segundo en que replicar.py la imprimió; el reloj de abajo es el tiempo real medido.

Uso:
    python video_replica.py        # -> figuras/replica_en_vivo.mp4 y .png (cuadro final)
"""
import os
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

FPS = 10


def cpu():
    with open("/proc/cpuinfo") as f:
        modelo = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    return f"{modelo}, {os.cpu_count()} núcleos, sin GPU"


def correr():
    """Corre replicar.py y devuelve [(segundo, línea)] y la duración total."""
    t0 = time.time()
    p = subprocess.Popen([sys.executable, "-u", "replicar.py", "qubit_x"],
                         stdout=subprocess.PIPE, text=True)
    lineas = [(time.time() - t0, l.rstrip("\n")) for l in p.stdout]
    p.wait()
    return lineas, time.time() - t0


def main():
    cabecera = [f"$ python replicar.py qubit_x        # {cpu()}",
                "  4 métodos x 10 semillas (3, 7, 11, 19, 23, 29, 31, 37, 41, 43), en paralelo", ""]
    lineas, total = correr()
    print(f"replicar.py tardó {total:.1f} s")
    final = total + 6                              # unos segundos para leer la tabla

    fig = plt.figure(figsize=(12.8, 7.2), facecolor="#1e1e1e")
    texto = fig.text(0.02, 0.96, "", va="top", ha="left", family="monospace",
                     fontsize=12.5, color="#e6e6e6")
    reloj = fig.text(0.98, 0.03, "", ha="right", family="monospace", fontsize=13, color="#7fd17f")
    fig.text(0.02, 0.03, "Grabación de una corrida real en este portátil, a velocidad real.",
                    family="monospace", fontsize=10, color="#999999")

    escritor = FFMpegWriter(fps=FPS, bitrate=2500)
    with escritor.saving(fig, "figuras/replica_en_vivo.mp4", dpi=100):
        for i in range(int(final * FPS) + 1):
            t = i / FPS
            visibles = [l for s, l in lineas if s <= t]
            corriendo = t < total
            texto.set_text("\n".join(cabecera + visibles
                                     + (["corriendo" + "." * (i // 5 % 4)] if corriendo else [])))
            reloj.set_text(f"{min(t, total):5.1f} s" + ("" if corriendo else "  listo"))
            escritor.grab_frame()
    fig.savefig("figuras/replica_en_vivo.png", dpi=100, facecolor=fig.get_facecolor())
    print("Guardado figuras/replica_en_vivo.mp4 y .png")


if __name__ == "__main__":
    main()
