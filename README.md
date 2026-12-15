# Replicación de Song, arXiv:2603.13020

Proyecto final de Computación Cuántica (UNAL, 2026-II, prof. Alcides Montoya), proyecto 5.
Pulsos de control para la compuerta X en un qubit con restricciones de amplitud, suavidad y
ancho de banda, optimizados con ADMM proximal inexacto (PADMM) y comparados con GRAPE y L-BFGS-B.

## Cómo correrlo

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute replicacion.ipynb   # todo, unos 2 minutos con 16 núcleos
```

O por partes:

```bash
python replicar.py     # tabla de replicación  -> resultados/qubit_x_tabla.md
python aporte.py       # barrido del corte wc  -> resultados/aporte_tabla.md
python figuras.py      # figuras/*.png (necesita las dos anteriores)
python pulso_constante.py   # por qué el pulso constante se queda en F ~ 0.89
python animacion.py    # figuras/bloch_semilla19.gif y .mp4: L-BFGS-B contra PADMM-Warm en la esfera de Bloch
python video_replica.py     # figuras/replica_en_vivo.mp4: grabación de replicar.py a velocidad real (necesita ffmpeg)
```

Las semillas son fijas: dos corridas dan exactamente los mismos números.

## Archivos

- `replicacion.ipynb`: notebook completo, con la verificación del gradiente.
- `estudio.ipynb`: el mismo trabajo reconstruido paso a paso para estudiarlo (12 secciones, de la esfera
  de Bloch al barrido de wc), con una pregunta de control al final de cada una. Corre en 1 minuto.
- `pulsos/modelo.py`: Hamiltoniano, evolución por tramos, fidelidad y gradiente exacto.
- `pulsos/restricciones.py`: caja, corte de Fourier, umbral suave, variación total.
- `pulsos/optimizadores.py`: GRAPE, L-BFGS-B, PADMM y PADMM-Warm.
- `pulsos/configuracion.py`: parámetros de la Tabla 2 de la v1 del paper y semillas.
- `informe/informe.pdf`: informe tipo paper (fuente en `informe.tex`, se compila con `pdflatex` desde esa carpeta).
- `presentacion/presentacion.pdf`: diapositivas de la presentación (Beamer, misma forma de compilar).

## Resultado

Con las semillas del autor se reproduce la Tabla I del paper para la compuerta X en un qubit
en todos los decimales publicados: fidelidad media, intervalo del 95 %, variación total y
exceso de banda de GRAPE, L-BFGS-B, PADMM y PADMM-Warm (`resultados/qubit_x_tabla.md`).

## Lo que el paper no dice y cómo se resolvió

La coincidencia exacta indica que estas cuatro elecciones son las del autor:

- Semillas 3, 7, 11, 19, 23, 29, 31, 37, 41, 43 (las da la v1, sección 3).
- Pulso inicial: ruido gaussiano de desviación 0.02 por tramo con `np.random.default_rng(semilla)`.
- Paso de GRAPE 0.2, elegido en las semillas 100 a 109. Con 0.1 GRAPE casi no sale de F = 0
  y con 0.5 llega siempre a F = 1.
- El corte wc está en ciclos por unidad de tiempo (`np.fft.rfftfreq`, sin 2 pi). Leído en
  radianes, PADMM da 0.469 en vez de 0.6306 con estas mismas semillas.
- Exceso de banda = suma de |coeficiente de rfft|^2 por encima del corte, en todos los canales.
  La energía en el tiempo, ||u - P_B(u)||^2, da unas 20 veces menos.

Krotov, el qutrit y el entrelazador de dos qubits del paper no están incluidos.
