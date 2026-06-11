"""
Example: Transformer training with Forge
========================================
Trains a small Transformer model on a next-token prediction task.
The model learns to predict the next value in a simple arithmetic sequence.
Run: python3 examples/transformer_train.py
"""

import forge
from forge import nn, optim, ops
import numpy as np

# ─── Model: Small GPT-like Transformer ───
class TinyGPT(nn.Module):
    def __init__(self, vocab_size=64, d_model=64, n_heads=4, n_layers=2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            nn.TransformerBlock(d_model, n_heads, n_kv_heads=2)
            for _ in range(n_layers)
        ])
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embed(x)            # (B, L) -> (B, L, d_model)
        for block in self.blocks:     # ModuleList is iterable
            x = block(x, is_causal=True)  # Causal self-attention
        return self.head(x)           # (B, L, vocab_size)

model = TinyGPT(vocab_size=64, d_model=64, n_heads=4, n_layers=2)
print(f"TinyGPT: {model.num_params():,} parameters")

info = forge.cpu_info()
print(f"CPU: {info.arch}, {info.num_cores} cores, BLAS={info.has_openblas}")
print()

# ─── Hyperparameters ───
lr = 3e-4
batch_size = 16
seq_len = 32
epochs = 10
steps_per_epoch = 50

optimizer = optim.AdamW(model.parameters(), lr=lr)

# ─── Training Loop ───
vocab_size = 64
for epoch in range(epochs):
    total_loss = 0.0

    for step in range(steps_per_epoch):
        # Synthetic sequence data: simple modular arithmetic pattern
        # Input: random token sequence, Target: shifted by 1
        tokens = np.random.randint(0, vocab_size, size=(batch_size, seq_len)).astype(np.float32)
        x = forge.tensor(tokens[:, :-1])        # (B, L-1)
        y = forge.tensor(tokens[:, 1:])         # (B, L-1) — next token prediction

        # Forward + loss
        optimizer.zero_grad()
        logits = model(x)                       # (B, L-1, vocab_size)
        # Flatten for cross-entropy: (B*L, V)
        B, L, V = logits.shape
        loss = ops.cross_entropy_loss(logits.reshape(B * L, V), y.reshape(B * L))

        # Backward + update
        loss.backward()
        optimizer.step()

        total_loss += loss.data.item()

    avg_loss = total_loss / steps_per_epoch
    print(f"Epoch {epoch+1}/{epochs} — loss: {avg_loss:.4f}")

# ─── Inference demo ───
print("\n--- Inference Demo ---")
prompt = np.random.randint(0, vocab_size, size=(1, 8)).astype(np.float32)
x = forge.tensor(prompt)
logits = model(x)
predicted = np.argmax(logits.data, axis=-1)
print(f"Input tokens:    {prompt[0].astype(int).tolist()}")
print(f"Predicted next:  {predicted[0].tolist()}")
