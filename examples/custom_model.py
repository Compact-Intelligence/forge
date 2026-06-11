"""
Example: Custom model with Forge
================================
Shows how to subclass nn.Module to build your own architecture.
This example builds a simple character-level language model.
Run: python3 examples/custom_model.py
"""

import forge
from forge import nn, optim, ops
import numpy as np
import os

# Save checkpoints to /tmp to avoid polluting project directory
CKPT_DIR = "/tmp/forge_examples"
os.makedirs(CKPT_DIR, exist_ok=True)


# ─── Custom Model Definition ───
class CharLM(nn.Module):
    """A character-level language model with embedding, transformer, and LM head."""

    def __init__(self, vocab_size=128, d_model=48, n_heads=4):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        # Submodules — registered automatically for parameters()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.attn_block = nn.TransformerBlock(d_model, n_heads, n_kv_heads=2)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (batch, seq_len) with integer token IDs
        Returns:
            Tensor of shape (batch, seq_len, vocab_size) with logits
        """
        x = self.embed(x)                  # (B, L, d_model)
        x = self.attn_block(x, is_causal=True)  # Self-attention
        x = self.ff(x)                      # Feed-forward
        return self.lm_head(x)             # (B, L, vocab_size)


# ─── Instantiate ───
model = CharLM(vocab_size=128, d_model=48, n_heads=4)
print(f"CharLM: {model.num_params():,} parameters")
print()

# ─── Training ───
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

for step in range(100):
    # Synthetic character sequences
    tokens = np.random.randint(0, 128, size=(8, 16)).astype(np.float32)
    x = forge.tensor(tokens[:, :-1])
    y = forge.tensor(tokens[:, 1:])

    optimizer.zero_grad()
    logits = model(x)
    # Flatten for cross-entropy: (B*L, V)
    B, L, V = logits.shape
    loss = ops.cross_entropy_loss(logits.reshape(B * L, V), y.reshape(B * L))
    loss.backward()
    optimizer.step()

    if (step + 1) % 20 == 0:
        print(f"Step {step+1:3d} — loss: {loss.data.item():.4f}")

# ─── Save & Load ───
model.save(os.path.join(CKPT_DIR, "char_lm_checkpoint"))
print(f"\nCheckpoint saved ({model.num_params():,} params)")

# Load into a fresh model
loaded = CharLM(vocab_size=128, d_model=48, n_heads=4)
loaded.load(os.path.join(CKPT_DIR, "char_lm_checkpoint.npz"))
print("Checkpoint loaded successfully")
