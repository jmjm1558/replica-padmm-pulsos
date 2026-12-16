## Intento de la fila de Krotov (paquete krotov 1.3, QuTiP 4.7.6)

40 iteraciones, mismas 10 semillas y mismo pulso inicial, update_shape = 1, propagador exacto por tramos.

| lambda_a | F media | F mínima | TV | Exceso |
|---|---|---|---|---|
| paper (0.25) | 0.6456 [0.4102, 0.8809] | | 18.465 | 58.2 |
| 0.02 | 1.0000 | 1.0000 | 13.148 | 648.0 |
| 0.05 | 1.0000 | 1.0000 | 5.059 | 62.3 |
| 0.1 | 1.0000 | 1.0000 | 3.677 | 23.4 |
| 0.25 | 1.0000 [1.0000, 1.0000] | 1.0000 | 2.359 | 6.7 |
| 1.0 | 1.0000 | 1.0000 | 1.877 | 2.3 |
| 4.0 | 0.9985 | 0.9857 | 1.839 | 1.9 |

Ningún lambda_a reproduce la fila del paper: Krotov sale de las semillas atascadas (29 y 41) que frenan a GRAPE.
