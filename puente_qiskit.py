"""Puente con Qiskit: el pulso optimizado, convertido en compuerta, corre en Qiskit Aer.

Se toma la evolución U del pulso de PADMM-Warm con la mejor fidelidad, se mete en un
circuito como UnitaryGate y se aplica a |0>. Se compara la probabilidad de medir |1>
con la fidelidad de compuerta F = |Tr(X^dagger U)/2|^2.

Las dos cantidades no son la misma: F promedia sobre toda la compuerta y P(1) mira un solo
estado de entrada. Para U cerca de X las dos quedan cerca, y eso es lo que se muestra.

Uso:
    python puente_qiskit.py      # necesita qiskit y qiskit-aer
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from pulsos.configuracion import CONFIG, SEMILLAS
from pulsos.modelo import evolucion, fidelidad, tarea_qubit_x
from pulsos.optimizadores import padmm_warm, pulso_inicial

DISPAROS = 100_000


def mejor_pulso(tarea):
    c = CONFIG["qubit_x"]
    pulsos = {s: padmm_warm(tarea, pulso_inicial(tarea, s), c["warm"]["iter_grape"],
                            c["grape"]["paso"], **c["padmm"]) for s in SEMILLAS}
    s = max(pulsos, key=lambda k: fidelidad(tarea, pulsos[k]))
    return s, pulsos[s]


def main():
    tarea = tarea_qubit_x()
    semilla, u = mejor_pulso(tarea)
    U = evolucion(tarea, u)
    F = fidelidad(tarea, u)

    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U, label="pulso"), [0])
    exacta = Statevector(qc).probabilities()[1]          # sin ruido de muestreo

    qc.measure_all()
    sim = AerSimulator()
    cuentas = sim.run(qc, shots=DISPAROS, seed_simulator=1).result().get_counts()
    medida = cuentas.get("1", 0) / DISPAROS

    print(f"Pulso: PADMM-Warm, semilla {semilla}")
    print(f"Fidelidad de compuerta F            = {F:.4f}")
    print(f"P(1) desde |0>, vector de estado    = {exacta:.4f}")
    print(f"P(1) desde |0>, Aer, {DISPAROS} disparos = {medida:.4f}  "
          f"(error de muestreo ~ {np.sqrt(medida * (1 - medida) / DISPAROS):.4f})")
    print(qc.draw(output="text"))


if __name__ == "__main__":
    main()
