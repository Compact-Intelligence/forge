"""
Forge Test Suite — Core tensor operations and autograd.
"""

import sys
sys.path.insert(0, "/home/joshua/forge")

import numpy as np
import forge
from forge.tensor import Tensor, _unbroadcast
from forge import ops, nn, optim


def test_tensor_creation():
    """Test various tensor creation methods."""
    # From list
    t = forge.tensor([1.0, 2.0, 3.0])
    assert t.shape == (3,)
    assert t.dtype == np.float32
    
    # From numpy
    arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    t = forge.from_numpy(arr)
    assert t.dtype == np.float32  # auto-cast to float32
    
    # Factory functions
    t = forge.zeros(3, 4)
    assert t.shape == (3, 4)
    assert np.all(t.data == 0)
    
    t = forge.ones(2, 3)
    assert np.all(t.data == 1)
    
    t = forge.randn(5, 5)
    assert t.shape == (5, 5)
    
    t = forge.arange(10)
    assert t.shape == (10,)
    
    print("✓ Tensor creation")


def test_tensor_arithmetic():
    """Test basic arithmetic with autograd."""
    # Addition
    a = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = forge.tensor([4.0, 5.0, 6.0], requires_grad=True)
    c = a + b
    c.sum().backward()
    assert np.allclose(a.grad, [1.0, 1.0, 1.0]), f"Expected [1,1,1], got {a.grad}"
    assert np.allclose(b.grad, [1.0, 1.0, 1.0]), f"Expected [1,1,1], got {b.grad}"
    
    # Subtraction
    a = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = forge.tensor([4.0, 5.0, 6.0], requires_grad=True)
    c = a - b
    c.sum().backward()
    assert np.allclose(a.grad, [1.0, 1.0, 1.0])
    assert np.allclose(b.grad, [-1.0, -1.0, -1.0])
    
    # Multiplication
    a = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = forge.tensor([4.0, 5.0, 6.0], requires_grad=True)
    c = a * b
    c.sum().backward()
    assert np.allclose(a.grad, [4.0, 5.0, 6.0])
    assert np.allclose(b.grad, [1.0, 2.0, 3.0])
    
    # Scalar operations
    a = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    c = a * 2.0
    c.sum().backward()
    assert np.allclose(a.grad, [2.0, 2.0, 2.0])
    
    # Negation
    a = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    c = -a
    c.sum().backward()
    assert np.allclose(a.grad, [-1.0, -1.0, -1.0])
    
    # Power
    a = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    c = a ** 2
    c.sum().backward()
    assert np.allclose(a.grad, [2.0, 4.0, 6.0])
    
    print("✓ Tensor arithmetic + autograd")


def test_matmul():
    """Test matrix multiplication and its gradient."""
    A = forge.randn(3, 4, requires_grad=True)
    B = forge.randn(4, 2, requires_grad=True)
    C = A.matmul(B)
    C.sum().backward()
    
    # Verify forward
    expected = A.data @ B.data
    assert np.allclose(C.data, expected, atol=1e-5)
    
    # Verify backward: dL/dA = grad @ B^T, dL/dB = A^T @ grad
    expected_grad_A = np.ones((3, 2)) @ B.data.T
    expected_grad_B = A.data.T @ np.ones((3, 2))
    assert np.allclose(A.grad, expected_grad_A, atol=1e-5)
    assert np.allclose(B.grad, expected_grad_B, atol=1e-5)
    
    print("✓ Matrix multiplication + gradient")


def test_reductions():
    """Test sum, mean with autograd."""
    # Sum
    a = forge.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    s = a.sum()
    s.backward()
    assert np.allclose(s.item(), 10.0)
    assert np.allclose(a.grad, np.ones((2, 2)))
    
    # Mean
    a = forge.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    m = a.mean()
    m.backward()
    assert np.allclose(m.item(), 2.5)
    assert np.allclose(a.grad, np.ones((2, 2)) * 0.25)
    
    # Sum with axis
    a = forge.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    s = a.sum(axis=0)
    s.sum().backward()
    assert np.allclose(s.data, [5.0, 7.0, 9.0])
    
    print("✓ Reductions + autograd")


def test_broadcasting():
    """Test unbroadcast for gradient shapes."""
    # (3,) + (1,) broadcast
    grad = np.ones((3,))
    result = _unbroadcast(grad, (1,))
    assert result.shape == (1,)
    assert np.allclose(result, [3.0])
    
    # (3, 4) + (4,) broadcast
    grad = np.ones((3, 4))
    result = _unbroadcast(grad, (4,))
    assert result.shape == (4,)
    assert np.allclose(result, [3.0, 3.0, 3.0, 3.0])
    
    # Scalar broadcast
    grad = np.ones((3, 4))
    result = _unbroadcast(grad, ())
    assert np.allclose(result, 12.0)
    
    print("✓ Broadcasting gradient handling")


def test_activations():
    """Test activation functions and their gradients."""
    # ReLU
    a = forge.tensor([-1.0, 0.0, 1.0, 2.0], requires_grad=True)
    b = ops.relu(a)
    b.sum().backward()
    assert np.allclose(b.data, [0.0, 0.0, 1.0, 2.0])
    assert np.allclose(a.grad, [0.0, 0.0, 1.0, 1.0])
    
    # Sigmoid
    a = forge.tensor([0.0], requires_grad=True)
    b = ops.sigmoid(a)
    b.backward()
    assert np.allclose(b.data, [0.5])
    assert np.allclose(a.grad, [0.25])
    
    # Softmax
    a = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = ops.softmax(a)
    assert np.allclose(b.data.sum(), 1.0)  # sums to 1
    
    # Log-softmax
    a = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    b = ops.log_softmax(a)
    assert np.allclose(np.exp(b.data).sum(), 1.0, atol=1e-5)
    
    print("✓ Activation functions + gradients")


def test_normalization():
    """Test LayerNorm and RMSNorm."""
    x = forge.randn(2, 4, requires_grad=True)
    w = forge.ones(4, requires_grad=True)
    b = forge.zeros(4, requires_grad=True)
    
    # LayerNorm
    out = ops.layer_norm(x, w, b)
    out.sum().backward()
    
    # Output should be normalized (mean ~0, var ~1)
    assert np.allclose(out.data.mean(axis=-1), 0.0, atol=1e-5)
    
    # RMSNorm
    out2 = ops.rms_norm(x, w)
    out2.sum().backward()
    assert x.grad is not None
    
    print("✓ Normalization + gradients")


def test_cross_entropy():
    """Test cross-entropy loss."""
    logits = forge.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], requires_grad=True)
    targets = forge.tensor(np.array([2, 0]))
    
    loss = ops.cross_entropy_loss(logits, targets)
    loss.backward()
    
    # Loss should be positive
    assert loss.item() > 0
    # Gradient should exist
    assert logits.grad is not None
    assert logits.grad.shape == (2, 3)
    
    print("✓ Cross-entropy loss + gradient")


def test_mse_loss():
    """Test MSE loss."""
    pred = forge.tensor([1.0, 2.0, 3.0], requires_grad=True)
    target = forge.tensor([1.5, 2.5, 3.5])
    
    loss = ops.mse_loss(pred, target)
    loss.backward()
    
    assert np.allclose(loss.item(), 0.25)
    assert np.allclose(pred.grad, [-1/3, -1/3, -1/3], atol=1e-5)
    
    print("✓ MSE loss + gradient")


def test_nn_linear():
    """Test Linear layer forward and backward."""
    layer = nn.Linear(4, 2)
    x = forge.randn(3, 4, requires_grad=True)
    
    out = layer(x)
    loss = out.sum()
    loss.backward()
    
    assert out.shape == (3, 2)
    assert x.grad is not None
    assert layer.weight.grad is not None
    if layer.bias is not None:
        assert layer.bias.grad is not None
    
    print("✓ nn.Linear forward + backward")


def test_nn_sequential():
    """Test Sequential container."""
    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )
    
    x = forge.randn(2, 4)
    out = model(x)
    assert out.shape == (2, 2)
    
    # Test parameter counting
    params = model.parameters()
    assert len(params) == 4  # 2 weights + 2 biases
    
    print(f"✓ nn.Sequential (params: {model.num_params():,})")


def test_nn_transformer_block():
    """Test TransformerBlock forward pass."""
    block = nn.TransformerBlock(d_model=64, n_heads=4, n_kv_heads=2)
    x = forge.randn(2, 8, 64)  # (batch, seq, dim)
    
    out = block(x, is_causal=True)
    assert out.shape == (2, 8, 64)
    
    print(f"✓ TransformerBlock (params: {block.num_params():,})")


def test_optimizers():
    """Test SGD and AdamW optimizers."""
    # Simple quadratic: minimize (x-3)^2
    x = forge.tensor([0.0], requires_grad=True)
    opt = optim.SGD([x], lr=0.1, momentum=0.9)
    
    for _ in range(200):
        opt.zero_grad()
        loss = (x - forge.tensor([3.0])) ** 2
        loss.sum().backward()
        opt.step()
    
    assert np.allclose(x.data, [3.0], atol=0.2), f"SGD failed: x={x.data}"
    
    # AdamW
    x = forge.tensor([0.0], requires_grad=True)
    opt = optim.AdamW([x], lr=0.1)
    
    for _ in range(1000):
        opt.zero_grad()
        loss = (x - forge.tensor([3.0])) ** 2
        loss.sum().backward()
        opt.step()
    
    assert np.allclose(x.data, [3.0], atol=0.2), f"AdamW failed: x={x.data}"
    
    print("✓ Optimizers (SGD, AdamW)")


def test_lr_scheduler():
    """Test cosine LR scheduler."""
    opt = optim.SGD([forge.tensor([1.0], requires_grad=True)], lr=1e-3)
    sched = optim.CosineAnnealingLR(opt, warmup_iters=10, max_iters=100, min_lr=1e-5)
    
    lrs = []
    for _ in range(100):
        sched.step()
        lrs.append(opt.lr)
    
    # LR should warm up then decay
    assert lrs[0] < lrs[9]  # warmup increasing
    assert lrs[50] < lrs[9]  # cosine decaying
    
    print("✓ LR Scheduler")


def test_device_detection():
    """Test CPU auto-detection."""
    info = forge.cpu_info()
    
    assert info.arch in ("aarch64", "x86_64", "arm64", "armv7l", "riscv64")
    assert info.num_cores > 0
    assert info.optimal_threads > 0
    
    print(f"✓ Device detection: {info.arch}, {info.num_cores} cores, "
          f"optimal_threads={info.optimal_threads}, "
          f"OpenBLAS={info.has_openblas}, "
          f"NEON={info.has_neon}")


def test_model_save_load():
    """Test model serialization."""
    import tempfile, os
    
    model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )
    
    # Save
    with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
        path = f.name
    
    model.save(path)
    
    # Load into fresh model
    model2 = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2),
    )
    model2.load(path)
    
    # Verify weights match
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert np.allclose(p1.data, p2.data)
    
    os.unlink(path)
    print("✓ Model save/load")


def test_end_to_end_training():
    """Test a small model training on a simple task."""
    # Simple: learn to map 2D -> 2D (identity-ish)
    model = nn.Sequential(
        nn.Linear(2, 16),
        nn.ReLU(),
        nn.Linear(16, 16),
        nn.ReLU(),
        nn.Linear(16, 2),
    )
    
    opt = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.0)
    
    # Training data: x -> x*2
    np.random.seed(42)
    for step in range(500):
        x_np = np.random.randn(32, 2).astype(np.float32)
        y_np = x_np * 2.0
        
        x = forge.tensor(x_np)
        y = forge.tensor(y_np)
        
        opt.zero_grad()
        pred = model(x)
        loss = ops.mse_loss(pred, y)
        loss.backward()
        opt.step()
    
    # Check that loss decreased
    final_loss = loss.item()
    assert final_loss < 2.0, f"Training didn't converge: loss={final_loss}"
    
    print(f"✓ End-to-end training (final loss: {final_loss:.4f})")


def test_attention():
    """Test scaled dot-product attention."""
    q = forge.randn(2, 4, 8, 16, requires_grad=True)  # (batch, heads, seq, dim)
    k = forge.randn(2, 4, 8, 16, requires_grad=True)
    v = forge.randn(2, 4, 8, 16, requires_grad=True)
    
    out = ops.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert out.shape == (2, 4, 8, 16)
    
    loss = out.sum()
    loss.backward()
    
    assert q.grad is not None
    assert k.grad is not None
    assert v.grad is not None
    
    print("✓ Scaled dot-product attention + gradient")


def test_dropout():
    """Test dropout (training vs eval mode)."""
    x = forge.ones(100, 100)
    
    # Training mode — some elements zeroed
    out = ops.dropout(x, p=0.5, training=True)
    zero_frac = (out.data == 0).mean()
    assert 0.3 < zero_frac < 0.7, f"Dropout ratio unexpected: {zero_frac}"
    
    # Eval mode — no dropout
    out = ops.dropout(x, p=0.5, training=False)
    assert np.allclose(out.data, x.data)
    
    print("✓ Dropout")


def test_computation_graph():
    """Test complex computation graph with multiple paths."""
    a = forge.tensor([2.0], requires_grad=True)
    b = forge.tensor([3.0], requires_grad=True)
    
    # f(a, b) = a^2 + a*b + b^2
    c = a ** 2
    d = a * b
    e = b ** 2
    f = c + d + e
    
    f.backward()
    
    # df/da = 2a + b = 4 + 3 = 7
    # df/db = a + 2b = 2 + 6 = 8
    assert np.allclose(a.grad, [7.0]), f"Expected [7.0], got {a.grad}"
    assert np.allclose(b.grad, [8.0]), f"Expected [8.0], got {b.grad}"
    
    print("✓ Complex computation graph")


# ─── Run All Tests ────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("FORGE — Test Suite")
    print("=" * 60)
    
    tests = [
        test_tensor_creation,
        test_tensor_arithmetic,
        test_matmul,
        test_reductions,
        test_broadcasting,
        test_activations,
        test_normalization,
        test_cross_entropy,
        test_mse_loss,
        test_nn_linear,
        test_nn_sequential,
        test_nn_transformer_block,
        test_optimizers,
        test_lr_scheduler,
        test_device_detection,
        test_model_save_load,
        test_end_to_end_training,
        test_attention,
        test_dropout,
        test_computation_graph,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ {test.__name__}: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print()
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed out of {len(tests)}")
    print("=" * 60)
