"""
Forge Ops — Differentiable operations: activations, losses, normalization.

All ops are architecture-portable — they dispatch to NumPy/OpenBLAS
which auto-selects NEON/SSE/AVX/VSX at runtime.
"""

from __future__ import annotations
import numpy as np
from forge.tensor import Tensor, _ensure_tensor


# ─── Activation Functions ─────────────────────────────────────────

def relu(x: Tensor) -> Tensor:
    out_data = np.maximum(x.data, 0)
    
    def _backward(grad):
        if x.requires_grad:
            x._accumulate_grad(grad * (x.data > 0).astype(grad.dtype))
    
    return Tensor(out_data, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def gelu(x: Tensor) -> Tensor:
    """GELU activation (exact form)."""
    from scipy.special import erf as _scipy_erf  # optional
    # Use tanh approximation for portability (no scipy dep)
    cdf = 0.5 * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x.data + 0.044715 * x.data ** 3)))
    out_data = x.data * cdf
    
    def _backward(grad):
        if x.requires_grad:
            # Derivative of GELU (tanh approx)
            inner = np.sqrt(2.0 / np.pi) * (x.data + 0.044715 * x.data ** 3)
            tanh_val = np.tanh(inner)
            sech2 = 1.0 - tanh_val ** 2
            deriv = 0.5 * (1.0 + tanh_val) + x.data * 0.5 * sech2 * np.sqrt(2.0 / np.pi) * (1.0 + 3 * 0.044715 * x.data ** 2)
            x._accumulate_grad(grad * deriv)
    
    return Tensor(out_data, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def silu(x: Tensor) -> Tensor:
    """SiLU / Swish activation: x * sigmoid(x)."""
    sig = 1.0 / (1.0 + np.exp(-x.data))
    out_data = x.data * sig
    
    def _backward(grad):
        if x.requires_grad:
            # d/dx [x * sigmoid(x)] = sigmoid(x) + x * sigmoid(x) * (1 - sigmoid(x))
            x._accumulate_grad(grad * (sig + x.data * sig * (1.0 - sig)))
    
    return Tensor(out_data, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def sigmoid(x: Tensor) -> Tensor:
    sig = 1.0 / (1.0 + np.exp(-np.clip(x.data, -500, 500)))
    
    def _backward(grad):
        if x.requires_grad:
            x._accumulate_grad(grad * sig * (1.0 - sig))
    
    return Tensor(sig, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def tanh(x: Tensor) -> Tensor:
    t = np.tanh(x.data)
    
    def _backward(grad):
        if x.requires_grad:
            x._accumulate_grad(grad * (1.0 - t ** 2))
    
    return Tensor(t, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    exp_x = np.exp(shifted)
    sm = exp_x / exp_x.sum(axis=axis, keepdims=True)
    
    def _backward(grad):
        if x.requires_grad:
            # Jacobian-vector product for softmax
            # d softmax_i / d x_j = sm_i * (delta_ij - sm_j)
            # grad @ Jacobian = sm * (grad - sum(grad * sm, keepdim))
            dot = (grad * sm).sum(axis=axis, keepdims=True)
            x._accumulate_grad(sm * (grad - dot))
    
    return Tensor(sm, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    log_sum_exp = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
    out_data = shifted - log_sum_exp
    sm = np.exp(out_data)
    
    def _backward(grad):
        if x.requires_grad:
            x._accumulate_grad(grad - sm * grad.sum(axis=axis, keepdims=True))
    
    return Tensor(out_data, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def exp(x: Tensor) -> Tensor:
    out_data = np.exp(x.data)
    
    def _backward(grad):
        if x.requires_grad:
            x._accumulate_grad(grad * out_data)
    
    return Tensor(out_data, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def log(x: Tensor) -> Tensor:
    out_data = np.log(x.data)
    
    def _backward(grad):
        if x.requires_grad:
            x._accumulate_grad(grad / x.data)
    
    return Tensor(out_data, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


def clip(x: Tensor, min_val: float, max_val: float) -> Tensor:
    out_data = np.clip(x.data, min_val, max_val)
    
    def _backward(grad):
        if x.requires_grad:
            mask = (x.data >= min_val) & (x.data <= max_val)
            x._accumulate_grad(grad * mask.astype(grad.dtype))
    
    return Tensor(out_data, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)


# ─── Normalization ────────────────────────────────────────────────

def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    """
    Layer Normalization.
    
    Args:
        x: Input tensor (..., D)
        weight: Scale parameter (D,)
        bias: Shift parameter (D,)
        eps: Epsilon for numerical stability
    """
    mean = x.data.mean(axis=-1, keepdims=True)
    var = x.data.var(axis=-1, keepdims=True)
    std_inv = 1.0 / np.sqrt(var + eps)
    x_norm = (x.data - mean) * std_inv
    out_data = x_norm * weight.data + bias.data
    
    def _backward(grad):
        D = x.shape[-1]
        if x.requires_grad:
            # Gradient through normalization
            dx_norm = grad * weight.data
            dvar = (dx_norm * (x.data - mean) * -0.5 * (var + eps) ** -1.5).sum(axis=-1, keepdims=True)
            dmean = (-dx_norm * std_inv).sum(axis=-1, keepdims=True) + dvar * (-2.0 / D * (x.data - mean).sum(axis=-1, keepdims=True))
            dx = dx_norm * std_inv + dvar * 2.0 / D * (x.data - mean) + dmean / D
            x._accumulate_grad(dx)
        if weight.requires_grad:
            weight._accumulate_grad((grad * x_norm).reshape(-1, D).sum(axis=0))
        if bias.requires_grad:
            bias._accumulate_grad(grad.reshape(-1, D).sum(axis=0))
    
    children = tuple(c for c in (x, weight, bias) if c.requires_grad)
    return Tensor(out_data, requires_grad=any(c.requires_grad for c in (x, weight, bias)),
                  _children=(x, weight, bias), _backward_fn=_backward)


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-5) -> Tensor:
    """
    RMS Normalization (simpler than LayerNorm, used in LLaMA).
    
    Args:
        x: Input tensor (..., D)
        weight: Scale parameter (D,)
        eps: Epsilon for numerical stability
    """
    rms = np.sqrt(x.data ** 2).mean(axis=-1, keepdims=True) + eps
    rms_inv = 1.0 / rms
    x_norm = x.data * rms_inv
    out_data = x_norm * weight.data
    
    def _backward(grad):
        D = x.shape[-1]
        if x.requires_grad:
            dx_norm = grad * weight.data
            # d/dx [x / sqrt(mean(x^2))]
            dx = dx_norm * rms_inv + x_norm * (-0.5 / D) * (x_norm * dx_norm).sum(axis=-1, keepdims=True)
            x._accumulate_grad(dx)
        if weight.requires_grad:
            weight._accumulate_grad((grad * x_norm).reshape(-1, D).sum(axis=0))
    
    children = tuple(c for c in (x, weight) if c.requires_grad)
    return Tensor(out_data, requires_grad=any(c.requires_grad for c in (x, weight)),
                  _children=(x, weight), _backward_fn=_backward)


# ─── Loss Functions ───────────────────────────────────────────────

def cross_entropy_loss(logits: Tensor, targets: Tensor, reduction: str = "mean") -> Tensor:
    """
    Cross-entropy loss from raw logits (numerically stable).
    
    Args:
        logits: (N, C) raw scores
        targets: (N,) integer class indices
        reduction: "mean" or "sum" or "none"
    """
    N, C = logits.shape
    # Log-softmax for numerical stability
    shifted = logits.data - logits.data.max(axis=-1, keepdims=True)
    log_sum_exp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    log_probs = shifted - log_sum_exp
    
    # Gather log probs for target classes
    target_log_probs = log_probs[np.arange(N), targets.data.astype(int)]
    
    if reduction == "mean":
        out_data = -target_log_probs.mean()
    elif reduction == "sum":
        out_data = -target_log_probs.sum()
    else:
        out_data = -target_log_probs
    
    softmax_probs = np.exp(log_probs)
    
    def _backward(grad):
        if logits.requires_grad:
            one_hot = np.zeros_like(logits.data)
            one_hot[np.arange(N), targets.data.astype(int)] = 1.0
            g = grad * (softmax_probs - one_hot)
            if reduction == "mean":
                g = g / N
            logits._accumulate_grad(g)
    
    return Tensor(out_data, requires_grad=logits.requires_grad,
                  _children=(logits,), _backward_fn=_backward)


def mse_loss(pred: Tensor, target: Tensor, reduction: str = "mean") -> Tensor:
    """Mean Squared Error loss."""
    diff = pred.data - target.data
    sq = diff ** 2
    
    if reduction == "mean":
        out_data = sq.mean()
    elif reduction == "sum":
        out_data = sq.sum()
    else:
        out_data = sq
    
    N = diff.size
    
    def _backward(grad):
        if pred.requires_grad:
            g = 2.0 * diff
            if reduction == "mean":
                g = g / N
            pred._accumulate_grad(grad * g)
        if target.requires_grad:
            g = -2.0 * diff
            if reduction == "mean":
                g = g / N
            target._accumulate_grad(grad * g)
    
    return Tensor(out_data, requires_grad=pred.requires_grad or target.requires_grad,
                  _children=(pred, target), _backward_fn=_backward)


def huber_loss(pred: Tensor, target: Tensor, delta: float = 1.0, reduction: str = "mean") -> Tensor:
    """Huber loss (robust to outliers)."""
    diff = pred.data - target.data
    abs_diff = np.abs(diff)
    quadratic = np.minimum(abs_diff, delta)
    linear = abs_diff - quadratic
    loss = 0.5 * quadratic ** 2 + delta * linear
    
    if reduction == "mean":
        out_data = loss.mean()
    elif reduction == "sum":
        out_data = loss.sum()
    else:
        out_data = loss
    
    N = diff.size
    
    def _backward(grad):
        g = np.where(abs_diff <= delta, diff, delta * np.sign(diff))
        if reduction == "mean":
            g = g / N
        if pred.requires_grad:
            pred._accumulate_grad(grad * g)
        if target.requires_grad:
            target._accumulate_grad(grad * (-g))
    
    return Tensor(out_data, requires_grad=pred.requires_grad or target.requires_grad,
                  _children=(pred, target), _backward_fn=_backward)


# ─── Attention ────────────────────────────────────────────────────

def scaled_dot_product_attention(
    q: Tensor, k: Tensor, v: Tensor,
    mask: Tensor = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
) -> Tensor:
    """
    Scaled Dot-Product Attention (graph-preserving — full autograd support).
    
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V
    
    All operations flow through the autograd graph so backward
    works correctly for q, k, v parameters.
    
    Args:
        q: Query tensor (..., L, D)
        k: Key tensor (..., S, D)
        v: Value tensor (..., S, D_v)
        mask: Optional attention mask (True = masked out)
        is_causal: Apply causal (lower-triangular) mask
    """
    d_k = q.shape[-1]
    scale = 1.0 / np.sqrt(d_k)

    # Q @ K^T — uses graph-preserving matmul + transpose
    kT = k.transpose(-2, -1)          # (..., D, S) — graph op
    scores = q.matmul(kT)             # (..., L, S) — graph op (dispatches to BLAS)
    scores = scores * scale            # graph op (scalar mul)

    # Apply causal or custom mask — graph-preserving masked_fill
    if is_causal:
        L, S = q.shape[-2], k.shape[-2]
        causal_mask_data = np.triu(np.ones((L, S), dtype=bool), k=1)
        causal_mask = Tensor(causal_mask_data, requires_grad=False)
        scores = scores.masked_fill(causal_mask, -1e9)
    elif mask is not None:
        scores = scores.masked_fill(mask, -1e9)

    # Softmax — graph op
    attn = softmax(scores, axis=-1)

    # Attention @ V — graph op
    out = attn.matmul(v)              # (..., L, D_v)

    return out


# ─── Utility ──────────────────────────────────────────────────────

def one_hot(x: Tensor, num_classes: int) -> Tensor:
    """Convert integer tensor to one-hot encoding."""
    return Tensor(np.eye(num_classes)[x.data.astype(int)], requires_grad=False)


def where(condition: Tensor, x: Tensor, y: Tensor) -> Tensor:
    """Element-wise where (conditional select)."""
    out_data = np.where(condition.data.astype(bool), x.data, y.data)
    requires_grad = x.requires_grad or y.requires_grad
    
    def _backward(grad):
        if x.requires_grad:
            x._accumulate_grad(grad * condition.data.astype(grad.dtype))
        if y.requires_grad:
            y._accumulate_grad(grad * (1 - condition.data.astype(grad.dtype)))
    
    return Tensor(out_data, requires_grad=requires_grad,
                  _children=(x, y), _backward_fn=_backward)


def dropout(x: Tensor, p: float = 0.5, training: bool = True) -> Tensor:
    """
    Dropout: randomly zero elements with probability p during training.
    Scales remaining elements by 1/(1-p) to preserve expectation.
    """
    if not training or p == 0.0:
        return x
    
    mask = (np.random.rand(*x.shape) > p).astype(x.dtype)
    out_data = x.data * mask / (1.0 - p)
    
    def _backward(grad):
        if x.requires_grad:
            x._accumulate_grad(grad * mask / (1.0 - p))
    
    return Tensor(out_data, requires_grad=x.requires_grad,
                  _children=(x,), _backward_fn=_backward)
