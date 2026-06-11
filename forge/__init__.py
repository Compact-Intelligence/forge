"""
Forge — CPU-first AI training framework.

Replaces torch for CPU training. Runs on any architecture (ARM, x86, RISC-V)
by delegating heavy matmuls to OpenBLAS via NumPy, with a custom autograd
engine, NN module system, and architecture-aware optimizers on top.

Quick start:
    import forge
    
    # Device detection
    info = forge.cpu_info()
    print(info.arch, info.num_cores, info.has_neon)
    
    # Tensors with autograd
    x = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x * x).sum()
    y.backward()
    print(x.grad)  # [2.0, 4.0, 6.0]
    
    # Build a model
    model = forge.nn.Sequential(
        forge.nn.Linear(784, 256),
        forge.nn.ReLU(),
        forge.nn.Linear(256, 10),
    )
    
    # Train
    opt = forge.optim.AdamW(model.parameters(), lr=1e-3)
    for x, y in dataloader:
        opt.zero_grad()
        loss = forge.ops.cross_entropy_loss(model(x), y)
        loss.backward()
        opt.step()
"""

from forge.tensor import (
    Tensor,
    tensor, zeros, ones, randn, rand, full,
    arange, linspace, from_numpy, cat, stack,
)
from forge.device import auto_device, cpu_info, configure_blas_threads
from forge import nn, optim, ops
from forge.data import Dataset, TensorDataset, DataLoader, Subset, random_split
from forge.trainer import Trainer

__version__ = "0.1.0"
__all__ = [
    # Core
    "Tensor", "tensor", "zeros", "ones", "randn", "rand", "full",
    "arange", "linspace", "from_numpy", "cat", "stack",
    # Device
    "auto_device", "cpu_info", "configure_blas_threads",
    # Submodules
    "nn", "optim", "ops",
    # Data
    "Dataset", "TensorDataset", "DataLoader", "Subset", "random_split",
    # Training
    "Trainer",
]
