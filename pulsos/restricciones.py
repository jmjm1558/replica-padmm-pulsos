"""Las restricciones del pulso y cómo se miden.

Caja de amplitud (conjunto A), corte de frecuencia (conjunto B, ec. 8 de la v1),
umbral suave para las normas L1, y las métricas de complejidad de la Tabla I.
"""
import numpy as np


def proyectar_caja(u, u_max):
    """Recorta cada valor a [-u_max, u_max]."""
    return np.clip(u, -u_max, u_max)


def frecuencias(N, dt):
    """Frecuencias de la transformada real, en ciclos por unidad de tiempo.

    Así lee el autor su corte wc: con wc = 1.8 en estas unidades se reproducen
    sus fidelidades de PADMM al cuarto decimal; leído como rad por unidad de
    tiempo no. Los armónicos son múltiplos de 1/T = 0.208.
    """
    return np.fft.rfftfreq(N, dt)


def proyectar_banda(u, wc, dt):
    """Borra las componentes de Fourier por encima de wc, canal por canal. P_B de la ec. (8)."""
    N = u.shape[1]
    espectro = np.fft.rfft(u, axis=1)
    espectro[:, frecuencias(N, dt) > wc] = 0
    return np.fft.irfft(espectro, n=N, axis=1)


def proyectar_admisible(u, u_max, wc, dt, iteraciones=200):
    """Proyecciones alternadas sobre caja y banda.

    Es lo que el paper aplica al pulso final antes de medir cualquier cosa.
    """
    for _ in range(iteraciones):
        u = proyectar_caja(proyectar_banda(u, wc, dt), u_max)
    return u


def umbral_suave(x, t):
    """soft_t(x) = signo(x) max(|x| - t, 0). Es el prox de t |x|."""
    return np.sign(x) * np.maximum(np.abs(x) - t, 0)


def diferencia(u):
    """(Du)_k = u_{k+1} - u_k, por canal."""
    return np.diff(u, axis=1)


def diferencia_T(v):
    """Transpuesta de D. Se necesita en el gradiente del lagrangiano aumentado."""
    M = v.shape[0]
    ceros = np.zeros((M, 1))
    return np.hstack([ceros, v]) - np.hstack([v, ceros])


def variacion_total(u):
    """Suma de |u_{k+1} - u_k| en todos los canales."""
    return float(np.abs(diferencia(u)).sum())


def exceso_banda(u, wc, dt):
    """Suma de |coeficiente de Fourier|^2 por encima del corte, en todos los canales.

    El paper no da la fórmula. Esta reproduce su Tabla I (1.24 para GRAPE y
    49.5 para L-BFGS-B); la energía en el tiempo, ||u - P_B(u)||^2, da unas
    20 veces menos.
    """
    espectro = np.fft.rfft(u, axis=1)
    return float(np.sum(np.abs(espectro[:, frecuencias(u.shape[1], dt) > wc]) ** 2))
