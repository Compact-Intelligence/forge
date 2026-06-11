"""
Example: MNIST-style MLP training with Forge
=============================================
Trains a 3-layer MLP on synthetic image data (10 classes, 784-dim input).
Run: python3 examples/mnist_mlp.py
"""

import forge
from forge import nn, optim, ops
import numpy as np

# ─── Model Definition ───
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)

print(f"Model: {model.num_params():,} parameters")
info = forge.cpu_info()
print(f"CPU: {info.arch}, {info.num_cores} cores, BLAS={info.has_openblas}, NEON={info.has_neon}")
print()

# ─── Hyperparameters ───
lr = 1e-3
batch_size = 64
epochs = 5
steps_per_epoch = 200

optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

# ─── Training Loop ───
for epoch in range(epochs):
    total_loss = 0.0
    correct = 0
    total = 0

    for step in range(steps_per_epoch):
        # Synthetic batch: random images + labels
        x = forge.randn(batch_size, 784)
        y = forge.tensor(np.random.randint(0, 10, size=(batch_size,)).astype(np.float32))

        # Forward + loss
        optimizer.zero_grad()
        logits = model(x)
        loss = ops.cross_entropy_loss(logits, y)

        # Backward + update
        loss.backward()
        optimizer.step()

        # Track metrics
        total_loss += loss.data.item()
        preds = np.argmax(logits.data, axis=1)
        targets = y.data.astype(int)
        correct += (preds == targets).sum()
        total += batch_size

    avg_loss = total_loss / steps_per_epoch
    accuracy = correct / total * 100
    print(f"Epoch {epoch+1}/{epochs} — loss: {avg_loss:.4f}, accuracy: {accuracy:.1f}%")

# ─── Save checkpoint ───
model.save("mnist_mlp_checkpoint.npy")
print(f"\nCheckpoint saved. Final accuracy: {accuracy:.1f}%")
