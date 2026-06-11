# Changelog

## v0.1.0 — Initial Release

### Core
- `forge.Tensor` with full autograd (reverse-mode AD)
- Graph-preserving operations: `+`, `-`, `*`, `/`, `**`, `@`, `reshape`, `transpose`, `matmul`, `repeat`, `masked_fill`, `sum`, `mean`, `max`
- Broadcasting with correct gradient unbroadcasting
- Batched matmul backward (handles mixed-dimension inputs)
- Tensor persistence: `.save()` / `Tensor.load()`

### Neural Network Modules (`forge.nn`)
- `Module` base class with `parameters()`, `num_params()`, `save/load`
- `Linear`, `Embedding`
- `ReLU`, `GELU`, `SiLU`, `Tanh`, `Sigmoid`
- `LayerNorm`, `Dropout`
- `Sequential`
- `MultiHeadAttention` with Grouped Query Attention (GQA)
- `TransformerBlock` (pre-norm, SwiGLU FF, GQA)
- `SwiGLU_FF` feed-forward block

### Operations (`forge.ops`)
- Losses: `cross_entropy_loss`, `mse_loss`, `binary_cross_entropy_loss`
- Activations: `relu`, `gelu`, `silu`, `sigmoid`, `tanh`, `softmax`, `log_softmax`
- Normalization: `layer_norm`
- Attention: `scaled_dot_product_attention` (causal + mask support)

### Optimizers (`forge.optim`)
- `SGD` with momentum
- `AdamW` with decoupled weight decay

### Training Infrastructure
- `DataLoader` with shuffling and batching
- `Dataset` base class
- `Trainer` loop helper with loss logging

### Hardware Detection (`forge.device`)
- CPU architecture detection (ARM, x86, RISC-V, PowerPC)
- Core count, OpenBLAS detection, NEON detection
- Optimal thread count configuration

### Testing
- 20-test suite covering autograd, modules, training, device detection
- All tests passing on ARM (aarch64) + x86_64

### Benchmarks (ARM Cortex-A76, Raspberry Pi 5)
- Small MLP: Forge **1.8x** faster than PyTorch
- Medium MLP: Forge **2.1x** faster than PyTorch
- Raw matmul 128x128: NumPy **4.0x** faster than PyTorch
- Large models: performance parity (~1.0x)
