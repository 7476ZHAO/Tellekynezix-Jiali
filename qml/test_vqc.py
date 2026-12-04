import pennylane as qml
import torch

from vqc import vqc, n_qubits


def test_input_output_dimensions():
    features = torch.tensor(
        [0.2, 0.4, 0.6, 0.8],
        dtype=torch.float64
    )

    assert len(features) == n_qubits

    weights = torch.randn(
        qml.StronglyEntanglingLayers.shape(
            n_layers=2,
            n_wires=n_qubits
        ),
        dtype=torch.float64,
        requires_grad=True
    )

    output = vqc(features, weights)

    assert len(output) == n_qubits