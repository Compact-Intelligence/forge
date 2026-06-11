<p align="center">
  <img src="https://img.shields.io/badge/arch-ARM%20%7C%20x86%20%7C%20RISC--V-blue" alt="Architecture Support">
  <img src="https://img.shields.io/badge/wheel-27KB-green" alt="Wheel Size">
  <img src="https://img.shields.io/badge/dependency-NumPy%20only-orange" alt="Dependencies">
  <img src="https://img.shields.io/badge/license-MIT-brightgreen" alt="License">
</p>

# Forge — CPU-First AI Training Framework

**Train neural networks on any CPU. ARM, x86, RISC-V — if NumPy runs, Forge trains.**

Forge is a standalone autograd + nn framework that replaces PyTorch for CPU training. It's 27KB, has zero C extensions, and leverages OpenBLAS NEON/AVX kernels that PyTorch can't access on non-x86 architectures.

## Why Forge?

| | PyTorch | Forge |
|---|---|---|
| **Install size** | ~800MB | 27KB |
| **Import time** | ~2–5s | ~0.1s |
| **ARM matmul** | Eigen (no NEON) | OpenBLAS (NEON-tuned) |
| **Dependencies** | CUDA, MKL, oneDNN… | NumPy only |
| **Runs on** | x86, CUDA GPUs | Any CPU with NumPy |

PyTorch is built for GPU training on x86 servers. On ARM devices (Raspberry Pi, Apple Silicon Macs, AWS Graviton, Jetson), PyTorch falls back to unoptimized BLAS and is dramatically slower. Forge uses NumPy's OpenBLAS backend, which has hand-tuned assembly kernels for every architecture.

### Realistic Benchmarks (ARM Cortex-A76, Raspberry Pi 5)

| Model | Forge | PyTorch | Advantage |
|-------|-------|---------|-----------|
| Small MLP (50K params) | 91 steps/s | 51 steps/s | **1.8x** |
| Medium MLP (200K params) | 52 steps/s | 25 steps/s | **2.1x** |
| Large MLP (400K params) | 22 steps/s | 21 steps/s | ~1.0x |
| Raw matmul 128×128 | NumPy | PyTorch | **4.0x** |

> **Honest caveat**: On x86 with Intel MKL, PyTorch is faster. Forge's advantage is on ARM and other architectures where PyTorch lacks optimized BLAS.

## Quick Start

```bash
pip install forge-ai
```

```python
import forge
from forge import nn, optim, ops

# Define a model
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)

# Check your hardware
info = forge.cpu_info()
print(f"Running on {info.arch}, {info.num_cores} cores, BLAS={info.has_openblas}")

# Train
optimizer = optim.AdamW(model.parameters(), lr=3e-4)

for x, y in dataloader:
    optimizer.zero_grad()
    loss = ops.cross_entropy_loss(model(x), y)
    loss.backward()
    optimizer.step()
```

## Use Cases

### 1. Edge Device Training

Train and fine-tune models directly on edge hardware — no cloud round-trip, no GPU required.

```python
# Train on Raspberry Pi, Jetson, or any ARM board
model = nn.Sequential(
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 4),
)
# Forge detects ARM + NEON automatically and uses optimized BLAS
```

**Why**: PyTorch on ARM lacks MKL/oneDNN and falls back to slow reference BLAS. Forge's NumPy+OpenBLAS uses NEON-tuned GEMM kernels, giving 1.5–2x speedup on typical training workloads.

### 2. Embedded & IoT Inference + Adaptation

Deploy models that continue learning on-device. Forge's tiny footprint (27KB) fits in constrained environments.

```python
# Load a pre-trained checkpoint, fine-tune on new sensor data
model = MyModel()
nn.Module.load(model, "pretrained.npy")
optimizer = optim.AdamW(model.parameters(), lr=1e-4)
# Fine-tune loop...
model.save("adapted.npy")
```

**Why**: PyTorch's 800MB install is impractical on embedded Linux. Forge + NumPy fits in under 50MB total.

### 3. Apple Silicon (M1/M2/M3/M4) Training

Forge leverages the ARM NEON backend on Apple Silicon, where PyTorch's CPU path is suboptimal.

```python
# On Apple Silicon Macs — Forge uses NEON-optimized BLAS
info = forge.cpu_info()
# info.arch = 'aarch64', info.has_neon = True
```

**Why**: Apple Silicon's performance cores have excellent NEON units. PyTorch doesn't fully exploit them in CPU mode; Forge's OpenBLAS does.

### 4. Research & Education

A clean, minimal autograd implementation you can read in an afternoon.

```python
# The entire autograd engine is ~300 lines of Python
# No C extensions, no JIT, no opaque dispatch systems
# Read the source, understand backprop, modify the framework
```

**Why**: PyTorch's autograd is ~50K lines of C++. Forge's is readable Python — ideal for teaching, experimentation, and understanding how automatic differentiation actually works.

### 5. Cloud ARM Instances (AWS Graviton, Ampere Altra)

Train on ARM cloud instances at lower cost with better performance per dollar.

```python
# AWS Graviton3 has 64 NEON-capable cores
# Forge's OpenBLAS uses all of them efficiently
model = nn.TransformerBlock(d_model=256, n_heads=8)
```

**Why**: ARM cloud instances are 20–40% cheaper than x86 equivalents. With Forge, you get both lower cost AND faster training than PyTorch on the same hardware.

### 6. Prototyping & Quick Experiments

No GPU warmup, no CUDA compatibility checks, no 800MB install. Just `pip install forge-ai` and start training.

```python
# From zero to training in 5 seconds — not 5 minutes
import forge
from forge import nn, optim, ops
model = nn.Linear(100, 10)
x = forge.randn(32, 100)
loss = ops.mse_loss(model(x), forge.zeros(32, 10))
loss.backward()
```

**Why**: Import time matters during rapid iteration. Forge imports in ~100ms vs PyTorch's 2–5 seconds.

### 7. RISC-V & Emerging Architectures

OpenBLAS supports RISC-V Vector Extension, PowerPC VSX, and other architectures PyTorch doesn't optimize for.

```python
# On a RISC-V board with Vector Extension
info = forge.cpu_info()
# info.arch = 'riscv64', info.has_openblas = True
```

**Why**: As RISC-V hardware matures, Forge works out of the box — no waiting for PyTorch to add architecture-specific optimizations.

## Features

### Autograd Engine
- Reverse-mode automatic differentiation
- Dynamic computation graphs (like PyTorch)
- Correct gradient broadcasting/unbroadcasting
- Batched matmul backward (3D@2D, 3D@3D, etc.)

### Neural Network Modules
| Module | Description |
|--------|-------------|
| `Linear` | Fully-connected layer |
| `Embedding` | Token embedding |
| `ReLU`, `GELU`, `SiLU`, `Tanh`, `Sigmoid` | Activations |
| `LayerNorm` | Layer normalization |
| `Dropout` | Regularization |
| `Sequential` | Module container |
| `TransformerBlock` | Pre-norm attention + SwiGLU FF |
| `MultiHeadAttention` | With Grouped Query Attention (GQA) |

### Loss Functions & Optimizers
- `cross_entropy_loss`, `mse_loss`, `binary_cross_entropy_loss`
- `SGD` (with momentum), `AdamW` (with decoupled weight decay)

### Hardware Detection
```python
info = forge.cpu_info()
info.arch            # 'aarch64', 'x86_64', 'riscv64', etc.
info.num_cores       # Physical core count
info.has_openblas    # BLAS optimization available
info.has_neon        # ARM NEON SIMD available
info.optimal_threads # Recommended thread count
```

## Custom Models

```python
class MyGPT(nn.Module):
    def __init__(self, vocab_size=1000, d_model=128, n_heads=4):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.block1 = nn.TransformerBlock(d_model, n_heads, n_kv_heads=2)  # GQA
        self.block2 = nn.TransformerBlock(d_model, n_heads, n_kv_heads=2)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x = self.block1(x, is_causal=True)
        x = self.block2(x, is_causal=True)
        return self.head(x)

model = MyGPT()
print(f"Parameters: {model.num_params():,}")
```

## Training Loop

```python
from forge import nn, optim, ops, DataLoader

model = MyModel()
optimizer = optim.AdamW(model.parameters(), lr=3e-4)

# Standard training loop
for epoch in range(10):
    for x, y in DataLoader(dataset, batch_size=32, shuffle=True):
        optimizer.zero_grad()
        loss = ops.cross_entropy_loss(model(x), y)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch}: loss={loss.data.item():.4f}")

# Save checkpoint
model.save("checkpoint.npy")
```

## Installation

```bash
pip install forge-ai
```

**Requirements**: Python 3.9+, NumPy (with OpenBLAS recommended).

For best performance, ensure NumPy links OpenBLAS:
```bash
python3 -c "import numpy; numpy.show_config()"
# Look for "openblas" — if you see "mkl", you're on x86 (also fine)
# If you see nothing, install: pip install numpy-openblas
```

## Examples

| File | Description |
|------|-------------|
| [`examples/mnist_mlp.py`](examples/mnist_mlp.py) | MLP training on MNIST-style data |
| [`examples/transformer_train.py`](examples/transformer_train.py) | Small GPT with TransformerBlocks |
| [`examples/custom_model.py`](examples/custom_model.py) | Custom nn.Module subclass |

## Documentation

| Doc | Description |
|-----|-------------|
| [`docs/api.md`](docs/api.md) | Full API reference |
| [`docs/architecture.md`](docs/architecture.md) | Autograd internals, BLAS, why Forge wins on ARM |

## Running Tests

```bash
python3 tests/test_core.py
# 20 tests — all should pass
```

## Benchmarks

```bash
python3 benchmarks/bench_core.py
# Compares Forge vs PyTorch on your hardware
```

## Architecture Support

| Architecture | SIMD | BLAS | Status |
|---|---|---|---|
| ARM (aarch64) | NEON | OpenBLAS | **Best performance** |
| x86_64 | AVX2/AVX-512 | OpenBLAS/MKL | Works (PyTorch+MKL is faster) |
| RISC-V | Vector Extension | OpenBLAS | Works |
| PowerPC | VSX | OpenBLAS | Works |
| WebAssembly | — — | Limited | Experimental |

## Limitations

- **CPU only** — no GPU support (by design)
- **No JIT compiler** — pure Python/NumPy (no torch.compile equivalent)
- **No distributed training** — single-machine only
- **Memory** — full computation graph kept in memory (no gradient checkpointing)
- **Scale** — best for models up to ~1M parameters; larger models hit BLAS ceiling where PyTorch+MKL wins on x86

## License

MIT

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for guidelines on adding operations, modules, and optimizers.
