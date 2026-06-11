# Forge Architecture

## Why Forge Exists

PyTorch dominates GPU training, but its CPU story is architecture-dependent:

- **x86**: PyTorch ships with Intel MKL / oneDNN — heavily optimized
- **ARM / RISC-V / other**: PyTorch has no optimized CPU backend — it falls back to slow reference implementations
- **Edge devices**: PyTorch is often overkill (huge dependency, GPU-first design, slow import)

Forge fills this gap: a minimal training framework that leverages NumPy + OpenBLAS, which has optimized BLAS kernels for **every architecture** — ARM NEON, x86 AVX, RISC-V Vector, PowerPC, etc.

---

## How Autograd Works

Forge uses **reverse-mode automatic differentiation** (backpropagation) with a dynamic computation graph.

### Forward Pass: Graph Construction

Every Tensor stores references to its parent tensors and the backward function:

```
z = x + y
  z._prev = [x, y]
  z._backward = lambda grad: (x.accumulate(grad), y.accumulate(grad))
```

The graph is built implicitly — no tape, no explicit context manager. Every operation on `Tensor` objects automatically registers the backward edge.

### Backward Pass: Topological Sort

When `loss.backward()` is called:

1. **Topological sort** the computation graph from the loss tensor to all leaves
2. **Reverse order traversal** — visit each node after all its dependents
3. **Accumulate gradients** — each parameter receives the sum of all gradient contributions

```python
def backward(self):
    topo = []
    visited = set()
    def build_topo(v):
        if v not in visited:
            visited.add(v)
            for parent in v._prev:
                build_topo(parent)
            topo.append(v)
    build_topo(self)
    
    self.grad = np.ones_like(self.data)
    for v in reversed(topo):
        v._backward()
```

### Gradient Unbroadcasting (`_unbroadcast`)

When broadcasting expands a tensor's shape for an operation, the gradient must be "unbroadcast" back to the original shape:

```python
# Example: (3, 4) + (4,) — the (4,) is broadcast to (3, 4)
# Gradient of sum is (3, 4), but the original (4,) tensor needs a (4,) gradient
# Solution: sum over the broadcast dimensions

def _unbroadcast(grad, shape):
    # Add leading dimensions that were broadcast
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # Sum over dimensions that were size-1
    for i, (gs, ss) in enumerate(zip(grad.shape, shape)):
        if ss == 1 and gs > 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad
```

This handles all broadcasting patterns: scalar expansion, dimension padding, and size-1 broadcasting.

---

## Batched Matmul Backward

The trickiest backward is `matmul`. NumPy supports batched matmul with broadcasting:

```
(B, L, D) @ (D, M) → (B, L, M)    # 3D @ 2D
(B, L, D) @ (B, D, M) → (B, L, M)  # 3D @ 3D
```

The backward must handle these cases:

| Input shapes | Output | grad for x | grad for y |
|---|---|---|---|
| `(m,k) @ (k,n)` | `(m,n)` | `grad @ y.T` | `x.T @ grad` |
| `(...,m,k) @ (k,n)` | `(...,m,n)` | `grad @ y.T` | `(x.T @ grad).sum over batch` |
| `(...,m,k) @ (...,k,n)` | `(...,m,n)` | `grad @ y.T` | `x.T @ grad` |

The key: after computing the raw backward, apply `_unbroadcast` to match the original parameter shapes.

---

## CPU Detection & BLAS

Forge probes the hardware at import time:

```python
import forge
info = forge.cpu_info()
# info.arch          → 'aarch64', 'x86_64', etc.
# info.num_cores     → physical core count
# info.has_openblas  → True if NumPy links OpenBLAS
# info.has_neon      → True on ARM with NEON SIMD
# info.optimal_threads → num_cores - 1 (leave 1 for OS)
```

### Why OpenBLAS matters

NumPy delegates `matmul` to its BLAS backend:

- **OpenBLAS**: Has hand-tuned NEON kernels for ARM, AVX2/AVX-512 for x86, VSX for PowerPC
- **MKL**: Intel-only, fastest on x86 but unavailable on ARM
- **Reference BLAS**: Unoptimized C — extremely slow

Forge sets `OMP_NUM_THREADS` to `optimal_threads` to avoid oversubscription on small devices.

---

## Why Forge is Faster on ARM

The performance advantage comes from the BLAS layer:

| Component | PyTorch (ARM) | Forge (ARM) |
|-----------|--------------|-------------|
| Matmul backend | Eigen (no NEON) | OpenBLAS (NEON-tuned) |
| GEMM kernel | Reference C | Optimized assembly |
| Framework overhead | High (dispatch, autograd metadata) | Minimal (thin Python wrapper) |
| Import time | ~2-5 seconds | ~0.1 seconds |
| Install size | ~800MB | ~27KB (wheel) |

On x86 with MKL, PyTorch would win — MKL is extremely well-optimized for Intel/AMD. Forge's niche is architectures where PyTorch's BLAS is unoptimized.

### Realistic performance (ARM Cortex-A76, Pi 5)

| Model size | Forge | PyTorch | Advantage |
|-----------|-------|---------|-----------|
| Small (50K) | 91 steps/s | 51 steps/s | 1.8x |
| Medium (200K) | 52 steps/s | 25 steps/s | 2.1x |
| Large (400K) | 22 steps/s | 21 steps/s | ~1.0x |

The advantage decreases for larger models because both frameworks hit the same BLAS ceiling — the framework overhead becomes negligible compared to the GEMM time.

---

## Memory Model

Forge uses a simple memory model:

- **Forward**: Each tensor holds a reference to its parents (`_prev: list[Tensor]`) and a backward closure
- **Backward**: Topological sort → reverse traversal → gradient accumulation
- **No tape**: Unlike PyTorch's tape-based autograd, Forge builds the graph incrementally during forward
- **No gradient checkpointing**: The full computation graph stays in memory until backward completes

For models up to ~1M parameters, this is efficient. For larger models, the memory overhead of keeping all intermediates alive can become significant — this is a known limitation and a target for future optimization.
