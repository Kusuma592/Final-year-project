from pathlib import Path

import matplotlib.pyplot as plt
import pennylane as qml
import torch

from .quantum_circuit import QuantumFeatureExtractor
from .config import NUM_QUBITS


def main():

    model = QuantumFeatureExtractor()

    # Sample input: 9 features
    inputs = torch.linspace(
        -1.0, 1.0, 9
    )

    # Create circuit diagram
    fig, ax = qml.draw_mpl(
        model.circuit
    )(inputs, model.weights)

    fig.set_size_inches(18, 6)

    output_dir = (
        Path("results") / "quantum" / "circuit"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "quantum_circuit.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Circuit diagram saved:", output_path)


if __name__ == "__main__":
    main()