import pennylane as qml
import torch

torch.manual_seed(42)

n_qubits = 4
n_layers = 2
dev = qml.device("default.qubit", wires=n_qubits)

features = torch.tensor(
    [0.2, 0.4, 0.6, 0.8],
    dtype=torch.float64
)


@qml.qnode(dev, interface="torch")
def strong_ansatz(features, weights):
    qml.AngleEmbedding(features, wires=range(n_qubits))

    qml.StronglyEntanglingLayers(
        weights,
        wires=range(n_qubits)
    )

    return [
        qml.expval(qml.PauliZ(i))
        for i in range(n_qubits)
    ]


@qml.qnode(dev, interface="torch")
def basic_ansatz(features, weights):
    qml.AngleEmbedding(features, wires=range(n_qubits))

    qml.BasicEntanglerLayers(
        weights,
        wires=range(n_qubits)
    )

    return [
        qml.expval(qml.PauliZ(i))
        for i in range(n_qubits)
    ]


strong_weights = torch.randn(
    qml.StronglyEntanglingLayers.shape(
        n_layers=n_layers,
        n_wires=n_qubits
    ),
    dtype=torch.float64,
    requires_grad=True
)

basic_weights = torch.randn(
    qml.BasicEntanglerLayers.shape(
        n_layers=n_layers,
        n_wires=n_qubits
    ),
    dtype=torch.float64,
    requires_grad=True
)

strong_output = strong_ansatz(features, strong_weights)
basic_output = basic_ansatz(features, basic_weights)

print("Input features:", features)

print("\nStronglyEntanglingLayers:")
print("Output:", strong_output)
print("Output dimension:", len(strong_output))

print("\nBasicEntanglerLayers:")
print("Output:", basic_output)
print("Output dimension:", len(basic_output))