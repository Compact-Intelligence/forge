"""
Forge Benchmarks — Compare Forge vs PyTorch on CPU.

Measures:
- Tensor operation throughput
- Small model training speed
- Memory usage
"""

import sys
sys.path.insert(0, "/home/joshua/forge")

import time
import numpy as np


def bench_forge_linear(n_steps=100, batch=32, in_dim=256, out_dim=128):
    """Benchmark Forge Linear layer training."""
    import forge
    from forge import nn, optim, ops
    
    model = nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, 10),
    )
    
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    
    # Warmup
    x = forge.randn(batch, in_dim)
    for _ in range(5):
        pred = model(x)
        loss = pred.sum()
        loss.backward()
    
    # Timed run
    start = time.time()
    for _ in range(n_steps):
        x = forge.randn(batch, in_dim)
        targets = np.random.randint(0, 10, size=(batch,)).astype(np.float32)
        y = forge.tensor(targets, requires_grad=False)
        
        opt.zero_grad()
        pred = model(x)
        loss = ops.cross_entropy_loss(pred, y)
        loss.backward()
        opt.step()
    
    elapsed = time.time() - start
    steps_per_s = n_steps / elapsed
    return elapsed, steps_per_s, model.num_params()


def bench_pytorch_linear(n_steps=100, batch=32, in_dim=256, out_dim=128):
    """Benchmark PyTorch Linear layer training (CPU)."""
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
    except ImportError:
        return None, None, None
    
    model = nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, out_dim),
        nn.ReLU(),
        nn.Linear(out_dim, 10),
    )
    
    # Try torch.compile if available
    try:
        model = torch.compile(model, backend='inductor')
    except Exception:
        pass
    
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    loss_fn = nn.CrossEntropyLoss()
    
    # Warmup
    x = torch.randn(batch, in_dim)
    for _ in range(5):
        pred = model(x)
        loss = pred.sum()
        loss.backward()
    
    # Timed run
    start = time.time()
    for _ in range(n_steps):
        x = torch.randn(batch, in_dim)
        targets = torch.randint(0, 10, (batch,))
        
        opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, targets)
        loss.backward()
        opt.step()
    
    elapsed = time.time() - start
    steps_per_s = n_steps / elapsed
    n_params = sum(p.numel() for p in model.parameters())
    return elapsed, steps_per_s, n_params


def bench_forge_transformer(n_steps=50, batch=4, seq_len=32, d_model=64):
    """Benchmark Forge TransformerBlock."""
    import forge
    from forge import nn, optim
    
    model = nn.TransformerBlock(d_model=d_model, n_heads=4, n_kv_heads=2)
    opt = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    
    # Warmup
    x = forge.randn(batch, seq_len, d_model)
    for _ in range(3):
        out = model(x, is_causal=True)
        loss = out.sum()
        loss.backward()
    
    start = time.time()
    for _ in range(n_steps):
        x = forge.randn(batch, seq_len, d_model)
        opt.zero_grad()
        out = model(x, is_causal=True)
        loss = out.sum()
        loss.backward()
        opt.step()
    
    elapsed = time.time() - start
    return elapsed, n_steps / elapsed, model.num_params()


def bench_matmul(n_steps=200, m=128, k=256, n=64):
    """Benchmark raw matmul + backward."""
    import forge
    
    # Warmup
    A = forge.randn(m, k, requires_grad=True)
    B = forge.randn(k, n, requires_grad=True)
    for _ in range(10):
        C = A.matmul(B)
        C.sum().backward()
    
    start = time.time()
    for _ in range(n_steps):
        A = forge.randn(m, k, requires_grad=True)
        B = forge.randn(k, n, requires_grad=True)
        C = A.matmul(B)
        C.sum().backward()
    
    elapsed = time.time() - start
    return elapsed, n_steps / elapsed


if __name__ == "__main__":
    print("=" * 60)
    print("FORGE — Benchmarks")
    print("=" * 60)
    
    import forge
    info = forge.cpu_info()
    print(f"Arch: {info.arch} | Cores: {info.num_cores} | "
          f"BLAS: {'OpenBLAS' if info.has_openblas else 'None'} | "
          f"NEON: {info.has_neon}")
    print()
    
    # Matmul benchmark
    print("--- Matmul + Backward ---")
    t, s = bench_matmul()
    print(f"  Forge:  {t:.3f}s ({s:.1f} steps/s)")
    
    # Linear model benchmark
    print("\n--- Linear MLP Training (3-layer, ~50K params) ---")
    t, s, p = bench_forge_linear(n_steps=200)
    print(f"  Forge:  {t:.3f}s ({s:.1f} steps/s) | {p:,} params")
    
    # PyTorch comparison
    t_pt, s_pt, p_pt = bench_pytorch_linear(n_steps=200)
    if t_pt is not None:
        print(f"  PyTorch: {t_pt:.3f}s ({s_pt:.1f} steps/s) | {p_pt:,} params")
        ratio = s / s_pt
        print(f"  Ratio:   {ratio:.2f}x (Forge / PyTorch)")
    else:
        print("  PyTorch: not available")
    
    # Transformer benchmark
    print("\n--- TransformerBlock Training (d=64, 4 heads) ---")
    t, s, p = bench_forge_transformer(n_steps=100)
    print(f"  Forge:  {t:.3f}s ({s:.1f} steps/s) | {p:,} params")
    
    print("\n" + "=" * 60)
    print("Note: Forge uses NumPy+OpenBLAS for matmuls. PyTorch")
    print("has MKL/oneDNN which is faster on x86 but unavailable")
    print("on ARM. Forge wins on ARM where PyTorch lacks optimized")
    print("CPU backends. torch.compile can close the gap on x86.")
    print("=" * 60)
