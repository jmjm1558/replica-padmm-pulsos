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
```

Las semillas son fijas: dos corridas dan exactamente los mismos números.

## Archivos

- `replicacion.ipynb`: notebook completo, con la verificación del gradiente.
- `pulsos/modelo.py`: Hamiltoniano, evolución por tramos, fidelidad y gradiente exacto.
- `pulsos/restricciones.py`: caja, corte de Fourier, umbral suave, variación total.
- `pulsos/optimizadores.py`: GRAPE, L-BFGS-B, PADMM y PADMM-Warm.
- `pulsos/configuracion.py`: parámetros de la Tabla 2 de la v1 del paper y semillas.
- `informe/informe.pdf`: informe tipo paper (fuente en `informe.tex`, se compila con `pdflatex` desde esa carpeta).
- `presentacion/presentacion.pdf`: diapositivas de la presentación (Beamer, misma forma de compilar).

## Lo que el paper no dice y aquí se supuso

- Semillas 20 a 29 (el paper solo nombra la 29).
- Pulso inicial: ruido gaussiano de escala 0.02 por tramo. La variación total de GRAPE
  (1.86 aquí, 1.781 en el paper) casi no se mueve del ruido inicial, lo que apoya esta lectura.
- Paso de GRAPE 0.2, elegido en las semillas 100 a 109. Con 0.1 GRAPE casi no sale de F = 0
  y con 0.5 llega siempre a F = 1.
- El corte wc se toma como frecuencia angular (rad por unidad de tiempo).
- Exceso de banda = ||u - P_B(u)||^2. El paper no da la fórmula, por eso solo se compara
  el orden de magnitud.
- Krotov, el qutrit y el entrelazador de dos qubits del paper no están incluidos.
