
import pennylane as qml
import torch
from torch import nn

torch.manual_seed(42)

# 1. Configure a one-qubit quantum simulator
dev = qml.device("default.qubit", wires=1)

# 2. Define a parameterized quantum circuit
@qml.qnode(dev, interface="torch")
def quantum_circuit(x, theta):
    qml.RX(x, wires=0)
    qml.RY(theta, wires=0)
    return qml.expval(qml.PauliZ(0))

# 3. Define a hybrid quantum-classical model
class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.classical = nn.Linear(1, 1, dtype=torch.float64)
        self.theta = nn.Parameter(torch.tensor(0.3, dtype=torch.float64))

    def forward(self, x):
        classical_output = self.classical(x)
        return quantum_circuit(classical_output.squeeze(), self.theta)

# 4. Initialize model, input, target, and optimizer
model = HybridModel()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

x = torch.tensor([[0.7]], dtype=torch.float64)
target = torch.tensor(0.5, dtype=torch.float64)

# 5. Perform one training step
prediction = model(x)
loss = (prediction - target) ** 2

optimizer.zero_grad()
loss.backward()

print("Prediction before update:", prediction.item())
print("Loss:", loss.item())
print("Quantum parameter gradient:", model.theta.grad.item())
print("Classical weight gradient:", model.classical.weight.grad.item())

optimizer.step()

# 6. Verify the updated model
print("Updated quantum parameter:", model.theta.item())
print("Prediction after update:", model(x).item())

print("\nHybrid Quantum-Classical integration successful!")
