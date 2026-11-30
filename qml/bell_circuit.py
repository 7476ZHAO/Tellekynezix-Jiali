import pennylane as qml

# 1. Create a two-qubit quantum simulator
dev = qml.device("default.qubit", wires=2)

# 2. Define the Bell circuit
@qml.qnode(dev)
def bell_circuit():
    qml.Hadamard(wires=0)
    qml.CNOT(wires=[0, 1])
    return qml.probs(wires=[0, 1])

# 3. Execute the quantum circuit
print("Circuit:")
print(qml.draw(bell_circuit)())

print("Probabilities:")
print(bell_circuit())