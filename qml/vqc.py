import pennylane as qml
import torch

torch.manual_seed(42)

n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev, interface="torch")
def vqc(features, weights):
    qml.AngleEmbedding(features, wires=range(n_qubits))
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))

    return [
        qml.expval(qml.PauliZ(i))
        for i in range(n_qubits)
    ]


# Sample Avatar-related features: [x, y, z, velocity]
features = torch.tensor(
    [0.2, 0.4, 0.6, 0.8],
    dtype=torch.float64
)

print("Input features:", features)

# Compare different circuit depths
for n_layers in [1, 2, 3]:

    weights = torch.randn(
        qml.StronglyEntanglingLayers.shape(
            n_layers=n_layers,
            n_wires=n_qubits
        ),
        dtype=torch.float64,
        requires_grad=True
    )

    output = vqc(features, weights)

    print(f"\nCircuit depth: {n_layers}")
    print("Circuit output:", output)
    print("Output dimension:", len(output))