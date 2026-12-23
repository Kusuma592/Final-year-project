import pennylane as qml
import torch
from torch import nn

from .config import NUM_QUBITS, DEFAULT_LAYERS


class QuantumFeatureExtractor(nn.Module):

    def __init__(self, n_layers=DEFAULT_LAYERS):
        super().__init__()

        self.n_layers = n_layers

        self.device = qml.device(
            "default.qubit",
            wires=NUM_QUBITS
        )

        # Trainable quantum circuit parameters
        self.weights = nn.Parameter(
            0.01 * torch.randn(
                n_layers,
                NUM_QUBITS,
                3
            )
        )

        @qml.qnode(
            self.device,
            interface="torch",
            diff_method="backprop"
        )
        def circuit(inputs, weights):

            for upload_round in range(3):

                # Encode 9 features into 3 qubits
                for wire in range(NUM_QUBITS):

                    feature_index = upload_round * NUM_QUBITS + wire

                    qml.RY(
                        inputs[feature_index],
                        wires=wire
                    )

                # Trainable rotation gates
                for wire in range(NUM_QUBITS):

                    qml.Rot(
                        weights[upload_round % self.n_layers, wire, 0],
                        weights[upload_round % self.n_layers, wire, 1],
                        weights[upload_round % self.n_layers, wire, 2],
                        wires=wire
                    )

                # Entanglement
                qml.CNOT(wires=[0, 1])
                qml.CNOT(wires=[1, 2])
                qml.CNOT(wires=[2, 0])

            return tuple(
                qml.expval(qml.PauliZ(wire))
                for wire in range(NUM_QUBITS)
            )

        self.circuit = circuit

    def forward(self, region_features):

        # Expected input: (batch, 64, 9)

        if region_features.ndim != 3:
            raise ValueError(
                "Input must have 3 dimensions"
            )

        if region_features.shape[-1] != 9:
            raise ValueError(
                "Each region must contain 9 features"
            )

        batch, regions, feature_count = region_features.shape

        # Convert normalized features into rotation angles
        angles = (
            region_features.clamp(0.0, 1.0) * 2.0 - 1.0
        ) * torch.pi

        flat = angles.reshape(
            batch * regions,
            feature_count
        )

        outputs = []

        # Process each region separately
        for i in range(flat.shape[0]):

            result = self.circuit(
                flat[i],
                self.weights
            )

            outputs.append(
                torch.stack(result)
            )

        quantum_output = torch.stack(outputs).to(
            dtype=region_features.dtype,
            device=region_features.device
        )

        return quantum_output.reshape(
            batch,
            regions,
            NUM_QUBITS
        )
