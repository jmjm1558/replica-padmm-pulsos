# Replicación de Song, arXiv:2603.13020

Proyecto final de Computación Cuántica (UNAL, 2026-II, prof. Alcides Montoya), proyecto 5.
Pulsos de control para un qubit con restricciones de amplitud, suavidad y ancho de banda,
optimizados con ADMM proximal inexacto (PADMM), comparados con GRAPE y L-BFGS-B.

## Cómo correrlo

```bash
pip install -r requirements.txt
python replicar.py qubit_x      # unos 2.5 minutos
```

Imprime la tabla de replicación y guarda las métricas por semilla en `resultados/qubit_x.json`.

## Archivos

- `pulsos/modelo.py`: Hamiltonianos, evolución por tramos, fidelidad y gradiente exacto.
- `pulsos/restricciones.py`: caja, corte de Fourier, umbral suave, variación total.
- `pulsos/optimizadores.py`: GRAPE, L-BFGS-B, PADMM y PADMM-Warm.
- `pulsos/configuracion.py`: parámetros de la Tabla 2 de la v1 del paper y semillas.

## Lo que el paper no dice y aquí se supuso

- Semillas 20 a 29 (el paper solo nombra la 29).
- Pulso inicial: ruido gaussiano de escala 0.02 por tramo. La variación total de GRAPE
  (1.86 aquí, 1.781 en el paper) casi no se mueve del ruido inicial, lo que apoya esta lectura.
- Paso de GRAPE 0.2, elegido en las semillas 100 a 109. Con 0.1 GRAPE casi no sale de F = 0
  y con 0.5 llega siempre a F = 1.
- El corte wc se toma como frecuencia angular (rad por unidad de tiempo).
- Exceso de banda = ||u - P_B(u)||^2. El paper no da la fórmula, por eso solo se compara
  el orden de magnitud.
- Krotov no está incluido.
