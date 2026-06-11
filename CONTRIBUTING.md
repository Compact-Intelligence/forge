# Contributing to Forge

Thanks for your interest in contributing! Forge is a community-driven project focused on CPU-first AI training.

## Quick Start

```bash
git clone https://github.com/Compact-Intelligence/forge.git
cd forge
pip install -e .
python3 tests/test_core.py  # All 20 tests should pass
```

## Code Style

- **Python 3.9+** — no f-string quirks, no walrus abuse
- **NumPy only** — no PyTorch, no JAX, no SciPy in core
- **Type hints** — all public functions should have type annotations
- **Docstrings** — Google-style docstrings on all public API
- **Line length** — 100 chars max

## Project Structure

```
forge/
├── forge/
│   ├── __init__.py    # Top-level: tensor creation, cpu_info
│   ├── tensor.py      # Tensor class + autograd engine
│   ├── device.py      # CPU detection (arch, cores, BLAS)
│   ├── nn/
│   │   └── __init__.py  # Neural network modules
│   ├── ops/
│   │   └── __init__.py  # Functional operations (losses, activations, attention)
│   ├── optim/
│   │   └── __init__.py  # Optimizers (SGD, AdamW)
│   ├── data.py        # DataLoader, Dataset
│   └── trainer.py     # Training loop helper
├── tests/
│   └── test_core.py   # Test suite
├── benchmarks/
│   └── bench_core.py  # Benchmark vs PyTorch
└── examples/
    ├── mnist_mlp.py
    ├── transformer_train.py
    └── custom_model.py
```

## Adding a New Operation

1. **Add the forward function** in `forge/ops/__init__.py`:

```python
def my_op(x: Tensor) -> Tensor:
    """Description of my_op."""
    out_data = np.my_op(x.data)
    
    def _backward(grad):
        # Compute gradient of input given output gradient
        x.accumulate(grad * some_derivative)
    
    return Tensor(out_data, _prev=[x], _backward=_backward)
```

2. **Add a test** in `tests/test_core.py`:

```python
def test_my_op():
    x = forge.randn(4, 4)
    out = ops.my_op(x)
    out.sum().backward()
    assert x.grad is not None
    assert x.grad.shape == x.shape
```

3. **Run tests**: `python3 tests/test_core.py`

## Adding a New nn.Module

1. **Subclass `nn.Module`** in `forge/nn/__init__.py`:

```python
class MyLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = Tensor(np.ones(dim))
        self.bias = Tensor(np.zeros(dim))
    
    def forward(self, x: Tensor) -> Tensor:
        return x * self.weight + self.bias
```

2. **Key rules**:
   - Always call `super().__init__()` first
   - Store trainable parameters as `self.xxx = Tensor(...)` — they're auto-collected by `parameters()`
   - Implement `forward(self, x) -> Tensor`
   - Use `ops.*` or `Tensor.*` methods (not raw `.data`) to preserve the computation graph

3. **Add a test** covering forward + backward + parameter count

## Adding an Optimizer

1. **Add in `forge/optim/__init__.py`**

2. **Must implement**:
   - `__init__(params, lr, ...)` — store params and hyperparams
   - `step()` — apply gradients to parameters
   - `zero_grad()` — set all param gradients to None

3. **Test**: train a small model for 50 steps, verify loss decreases

## Running Tests

```bash
python3 tests/test_core.py
```

All 20 tests must pass. Add tests for every new feature.

## Running Benchmarks

```bash
python3 benchmarks/bench_core.py
```

Compare Forge vs PyTorch on your hardware. Include results in PRs that affect performance.

## Pull Request Process

1. Fork the repo
2. Create a feature branch: `git checkout -b my-feature`
3. Make your changes + add tests
4. Ensure all tests pass
5. Open a PR against `main`
6. Describe the change, include benchmark results if performance-related

## Reporting Issues

- Include: Python version, OS/architecture, NumPy version
- Minimal reproduction script
- Expected vs actual behavior
