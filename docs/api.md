# Forge API Reference

## Module: `forge`

Top-level tensor creation and hardware introspection.

### Tensor Creation

| Function | Description |
|----------|-------------|
| `forge.tensor(data)` | Create tensor from NumPy array or list |
| `forge.randn(*shape)` | Random normal (mean=0, std=1) |
| `forge.zeros(*shape)` | Zeros tensor |
| `forge.ones(*shape)` | Ones tensor |
| `forge.randint(low, high, shape)` | Random integers in [low, high) |
| `forge.arange(start, stop, step)` | Range tensor |

### Hardware Info

```python
info = forge.cpu_info()
print(info.arch)          # 'aarch64', 'x86_64', etc.
print(info.num_cores)     # CPU core count
print(info.has_openblas)  # True if OpenBLAS is linked
print(info.has_neon)      # True on ARM with NEON SIMD
print(info.optimal_threads)  # Recommended thread count
```

---

## Class: `forge.Tensor`

The core data structure with automatic differentiation.

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `.data` | `ndarray` | Underlying NumPy array (read-only convention) |
| `.shape` | `tuple` | Tensor shape |
| `.ndim` | `int` | Number of dimensions |
| `.T` | `Tensor` | Transpose (reverses all axes) |
| `.grad` | `ndarray or None` | Gradient after backward() |

### Autograd

| Method | Description |
|--------|-------------|
| `.backward()` | Reverse-mode autodiff from this tensor |
| `.requires_grad` | Whether gradients are tracked (default True) |
| `.no_grad()` | Context manager to disable gradient tracking |

### Operations (graph-preserving)

All operations below build the computation graph for backpropagation.

| Method | Description |
|--------|-------------|
| `.reshape(*shape)` | Reshape (supports -1 for inference) |
| `.transpose(*axes)` | Permute axes (2-arg: swap; 0-arg: reverse all) |
| `.matmul(other)` | Matrix multiply (supports batched) |
| `.repeat(n, axis)` | Repeat elements along axis |
| `.masked_fill(mask, value)` | Fill where mask is True |
| `.sum(axis=None)` | Sum reduction |
| `.mean(axis=None)` | Mean reduction |
| `.max(axis=None)` | Max reduction |
| `.item()` | Extract scalar value |

### Arithmetic (graph-preserving)

| Operator | Description |
|----------|-------------|
| `a + b` | Addition (with broadcasting) |
| `a - b` | Subtraction |
| `a * b` | Multiplication (element-wise) |
| `a / b` | Division |
| `a ** b` | Power |
| `a @ b` | Matrix multiply (alias for matmul) |

### Persistence

| Method | Description |
|--------|-------------|
| `.save(path)` | Save tensor to .npy file |
| `Tensor.load(path)` | Load tensor from .npy file |

---

## Module: `forge.nn`

Neural network building blocks. All modules subclass `nn.Module`.

### Base Class: `nn.Module`

```python
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(64, 32)
        self.layer2 = nn.Linear(32, 10)
    
    def forward(self, x):
        x = forge.ops.relu(self.layer1(x))
        return self.layer2(x)
```

| Method | Description |
|--------|-------------|
| `.parameters()` | Return list of all trainable tensors |
| `.num_params()` | Total parameter count |
| `.save(path)` | Save all parameters to .npy |
| `Module.load(model, path)` | Load parameters into model instance |
| `.train()` | Set training mode (enables dropout) |
| `.eval()` | Set evaluation mode (disables dropout) |

### Layers

| Class | Signature | Description |
|-------|-----------|-------------|
| `Linear` | `Linear(in_features, out_features, bias=True)` | Fully-connected layer |
| `Embedding` | `Embedding(num_embeddings, embedding_dim)` | Lookup table for token IDs |

### Activations

| Class | Description |
|-------|-------------|
| `ReLU` | max(0, x) |
| `GELU` | Gaussian Error Linear Unit |
| `SiLU` | Sigmoid Linear Unit (Swish) |
| `Tanh` | Hyperbolic tangent |
| `Sigmoid` | Logistic sigmoid |

### Normalization

| Class | Signature | Description |
|-------|-----------|-------------|
| `LayerNorm` | `LayerNorm(dim, eps=1e-5)` | Layer normalization with learnable scale/bias |

### Regularization

| Class | Signature | Description |
|-------|-----------|-------------|
| `Dropout` | `Dropout(p=0.5)` | Random zeroing during training |

### Container

| Class | Description |
|-------|-------------|
| `Sequential` | Chain of modules, called in order |

### Transformer

| Class | Signature | Description |
|-------|-----------|-------------|
| `MultiHeadAttention` | `MultiHeadAttention(d_model, n_heads, n_kv_heads=None)` | Multi-head attention with optional GQA |
| `TransformerBlock` | `TransformerBlock(d_model, n_heads, n_kv_heads=None, ff_dim=None, dropout=0.1)` | Pre-norm transformer: LayerNorm → Attention → SwiGLU FF → LayerNorm |
| `SwiGLU_FF` | `SwiGLU_FF(d_model, ff_dim=None, dropout=0.1)` | SwiGLU feed-forward block |

---

## Module: `forge.ops`

Functional operations (no state, pure functions).

### Loss Functions

| Function | Signature | Description |
|----------|-----------|-------------|
| `cross_entropy_loss` | `(logits, targets)` | Softmax + NLL loss (targets are int class indices) |
| `mse_loss` | `(pred, target)` | Mean squared error |
| `binary_cross_entropy_loss` | `(pred, target)` | Binary cross-entropy |

### Activations

| Function | Description |
|----------|-------------|
| `relu(x)` | Rectified linear unit |
| `gelu(x)` | Gaussian error linear unit |
| `silu(x)` | Sigmoid linear unit |
| `sigmoid(x)` | Logistic sigmoid |
| `tanh(x)` | Hyperbolic tangent |
| `softmax(x, axis=-1)` | Softmax |
| `log_softmax(x, axis=-1)` | Log-softmax (numerically stable) |

### Normalization

| Function | Signature | Description |
|----------|-----------|-------------|
| `layer_norm` | `(x, weight, bias, eps=1e-5)` | Layer normalization |

### Attention

| Function | Signature | Description |
|----------|-----------|-------------|
| `scaled_dot_product_attention` | `(q, k, v, mask=None, dropout_p=0.0, is_causal=False)` | Scaled dot-product attention with optional causal mask |

---

## Module: `forge.optim`

### SGD

```python
optim = forge.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `params` | required | List of trainable tensors |
| `lr` | required | Learning rate |
| `momentum` | 0.0 | Momentum factor |

### AdamW

```python
optim = forge.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `params` | required | List of trainable tensors |
| `lr` | required | Learning rate |
| `betas` | (0.9, 0.999) | Adam beta coefficients |
| `weight_decay` | 0.01 | Decoupled weight decay |
| `eps` | 1e-8 | Numerical stability |

Both optimizers expose:

| Method | Description |
|--------|-------------|
| `.step()` | Apply gradients to parameters |
| `.zero_grad()` | Zero all parameter gradients |

---

## Module: `forge.data`

### Dataset

```python
class MyDataset(forge.data.Dataset):
    def __len__(self):
        return 1000
    
    def __getitem__(self, idx):
        return x_data[idx], y_data[idx]
```

### DataLoader

```python
loader = forge.DataLoader(dataset, batch_size=32, shuffle=True)
for x_batch, y_batch in loader:
    ...
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `dataset` | required | Dataset instance |
| `batch_size` | 32 | Samples per batch |
| `shuffle` | True | Shuffle each epoch |

---

## Module: `forge.trainer`

### Trainer

```python
trainer = forge.Trainer(
    model=model,
    optimizer=optim,
    loss_fn=forge.ops.cross_entropy_loss,
    epochs=10,
    log_every=100,
)
trainer.train(dataloader)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model` | required | nn.Module instance |
| `optimizer` | required | Optimizer instance |
| `loss_fn` | required | Loss function(logits, targets) → Tensor |
| `epochs` | 1 | Training epochs |
| `log_every` | 100 | Print loss every N steps |
