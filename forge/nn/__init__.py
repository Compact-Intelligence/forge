"""
Forge NN — Neural network building blocks.

Provides a Module system similar to torch.nn but CPU-optimized:
- Layer tracking and parameter management
- Common layers: Linear, Embedding, Sequential
- Normalization: LayerNorm, RMSNorm
- Activations: ReLU, GELU, SiLU, Sigmoid, Tanh
- Containers: Sequential, ModuleList
"""

from __future__ import annotations
import numpy as np
from typing import List, Optional, Tuple, Iterator
from forge.tensor import Tensor, _ensure_tensor
from forge import ops


# ─── Module System ────────────────────────────────────────────────

class Module:
    """
    Base class for all neural network modules.
    
    All model components should subclass this. It provides:
    - Parameter tracking (parameters(), named_parameters())
    - Recursive module tracking (modules(), named_modules())
    - Training/eval mode switching
    - Zero_grad convenience
    - State dict for serialization
    """
    
    def __init__(self):
        self._modules: dict[str, Module] = {}
        self._parameters: dict[str, Tensor] = {}
        self.training: bool = True
    
    def __setattr__(self, name: str, value):
        # Auto-register Module and Parameter attributes
        if isinstance(value, Module) and name != "_modules":
            self._modules[name] = value
        elif isinstance(value, Tensor) and value.requires_grad and name != "_parameters":
            self._parameters[name] = value
        object.__setattr__(self, name, value)
    
    def __repr__(self) -> str:
        lines = [f"{self.__class__.__name__}("]
        for name, param in self._parameters.items():
            lines.append(f"  {name}: {param.shape}")
        for name, mod in self._modules.items():
            lines.append(f"  ({name}): {mod}")
        lines.append(")")
        return "\n".join(lines)
    
    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement forward()"
        )
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def parameters(self) -> list[Tensor]:
        """Return all parameters recursively."""
        params = list(self._parameters.values())
        for mod in self._modules.values():
            params.extend(mod.parameters())
        return params
    
    def named_parameters(self, prefix: str = "") -> Iterator[Tuple[str, Tensor]]:
        """Return (name, parameter) pairs recursively."""
        for name, param in self._parameters.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, param
        for name, mod in self._modules.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield from mod.named_parameters(full_name)
    
    def modules(self) -> list["Module"]:
        """Return all sub-modules recursively."""
        mods = list(self._modules.values())
        for mod in self._modules.values():
            mods.extend(mod.modules())
        return mods
    
    def named_modules(self, prefix: str = "") -> Iterator[Tuple[str, "Module"]]:
        """Return (name, module) pairs recursively."""
        for name, mod in self._modules.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, mod
            yield from mod.named_modules(full_name)
    
    def zero_grad(self):
        """Zero all parameter gradients."""
        for p in self.parameters():
            p.zero_grad()
    
    def train(self, mode: bool = True):
        """Set training mode (affects dropout, batchnorm, etc.)."""
        self.training = mode
        for mod in self._modules.values():
            mod.train(mode)
        return self
    
    def eval(self):
        """Set evaluation mode."""
        return self.train(False)
    
    def num_params(self) -> int:
        """Total number of parameters."""
        return sum(p.numel() for p in self.parameters())
    
    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize all parameters to a dict of numpy arrays."""
        return {name: param.data.copy() for name, param in self.named_parameters()}
    
    def load_state_dict(self, state: dict[str, np.ndarray]):
        """Load parameters from a state dict."""
        for name, param in self.named_parameters():
            if name in state:
                param.data = state[name].astype(param.dtype)
            else:
                raise KeyError(f"Parameter '{name}' not found in state dict")
    
    def save(self, path: str):
        """Save model parameters to .npz file."""
        np.savez(path, **self.state_dict())
    
    def load(self, path: str):
        """Load model parameters from .npz file."""
        data = np.load(path)
        state = {k: data[k] for k in data.files}
        self.load_state_dict(state)
    
    def _init_weights_kaiming(self, fan_in: int, a: float = 0.0):
        """Kaiming/He initialization for ReLU-like activations."""
        std = np.sqrt(2.0 / (1 + a ** 2) / fan_in)
        return np.random.randn(fan_in).astype(np.float32) * std
    
    def _init_weights_xavier(self, fan_in: int, fan_out: int):
        """Xavier/Glorot initialization for sigmoid/tanh."""
        std = np.sqrt(2.0 / (fan_in + fan_out))
        return np.random.randn(fan_in, fan_out).astype(np.float32) * std


class Parameter(Tensor):
    """A Tensor that is automatically registered as a module parameter."""
    def __init__(self, data, requires_grad: bool = True):
        super().__init__(data, requires_grad=requires_grad)


# ─── Linear Layers ────────────────────────────────────────────────

class Linear(Module):
    """
    Fully connected linear layer: y = x @ W^T + b
    
    Args:
        in_features: Size of each input sample
        out_features: Size of each output sample
        bias: If False, no bias (default True)
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Kaiming uniform init
        std = 1.0 / np.sqrt(in_features)
        self.weight = Parameter(
            np.random.uniform(-std, std, (out_features, in_features)).astype(np.float32)
        )
        
        if bias:
            self.bias = Parameter(
                np.random.uniform(-std, std, (out_features,)).astype(np.float32)
            )
        else:
            self.bias = None
    
    def forward(self, x: Tensor) -> Tensor:
        # y = x @ W^T + b  — dispatches to OpenBLAS via NumPy
        # We need gradient to flow through self.weight, so use transpose op
        wT = self.weight.transpose(0, 1)  # (out, in) -> (in, out)
        out = x.matmul(wT)
        if self.bias is not None:
            out = out + self.bias
        return out


class Embedding(Module):
    """
    Lookup table embedding.
    
    Args:
        num_embeddings: Size of the dictionary
        embedding_dim: Size of each embedding vector
    """
    
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Parameter(
            np.random.randn(num_embeddings, embedding_dim).astype(np.float32) * 0.02
        )
    
    def forward(self, indices: Tensor) -> Tensor:
        """Look up embeddings by index."""
        return Tensor(self.weight.data[indices.data.astype(int)],
                      requires_grad=self.weight.requires_grad)
        # Note: simplified — proper embedding backward needs scatter-add


# ─── Normalization Layers ─────────────────────────────────────────

class LayerNorm(Module):
    """Layer Normalization over the last dimension."""
    
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = Parameter(np.ones(normalized_shape, dtype=np.float32))
        self.bias = Parameter(np.zeros(normalized_shape, dtype=np.float32))
    
    def forward(self, x: Tensor) -> Tensor:
        return ops.layer_norm(x, self.weight, self.bias, self.eps)


class RMSNorm(Module):
    """RMS Normalization (no mean subtraction, no bias)."""
    
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.weight = Parameter(np.ones(normalized_shape, dtype=np.float32))
    
    def forward(self, x: Tensor) -> Tensor:
        return ops.rms_norm(x, self.weight, self.eps)


# ─── Activation Modules ──────────────────────────────────────────

class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return ops.relu(x)


class GELU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return ops.gelu(x)


class SiLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return ops.silu(x)


class Sigmoid(Module):
    def forward(self, x: Tensor) -> Tensor:
        return ops.sigmoid(x)


class Tanh(Module):
    def forward(self, x: Tensor) -> Tensor:
        return ops.tanh(x)


class Softmax(Module):
    def __init__(self, axis: int = -1):
        super().__init__()
        self.axis = axis
    
    def forward(self, x: Tensor) -> Tensor:
        return ops.softmax(x, axis=self.axis)


# ─── Container Modules ────────────────────────────────────────────

class Sequential(Module):
    """Sequential container — chains modules in order."""
    
    def __init__(self, *modules: Module):
        super().__init__()
        for i, mod in enumerate(modules):
            setattr(self, str(i), mod)
    
    def forward(self, x: Tensor) -> Tensor:
        for mod in self._modules.values():
            x = mod(x)
        return x


class ModuleList(Module):
    """List of modules — accessible by index."""
    
    def __init__(self, modules: list[Module] = None):
        super().__init__()
        if modules is not None:
            for i, mod in enumerate(modules):
                setattr(self, str(i), mod)
    
    def __len__(self):
        return len(self._modules)
    
    def __getitem__(self, idx):
        keys = sorted(self._modules.keys(), key=int)
        return self._modules[keys[idx]]
    
    def forward(self, x: Tensor) -> list[Tensor]:
        return [mod(x) for mod in self._modules.values()]


# ─── Dropout ──────────────────────────────────────────────────────

class Dropout(Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        self.p = p
    
    def forward(self, x: Tensor) -> Tensor:
        return ops.dropout(x, p=self.p, training=self.training)


# ─── Transformer Components ───────────────────────────────────────

class MultiHeadAttention(Module):
    """
    Multi-Head Attention with optional Grouped-Query Attention (GQA).
    
    Args:
        d_model: Model dimension
        n_heads: Number of query heads
        n_kv_heads: Number of key/value heads (for GQA). Default = n_heads.
        dropout: Dropout probability
    """
    
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int = None, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        
        n_kv_heads = n_kv_heads or n_heads
        assert n_heads % n_kv_heads == 0, f"n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads  # GQA repeat factor
        self.dropout_p = dropout
        
        self.wq = Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = Linear(n_heads * self.head_dim, d_model, bias=False)
    
    def forward(self, x: Tensor, mask: Tensor = None, is_causal: bool = False) -> Tensor:
        B, L, _ = x.shape
        
        q = self.wq(x).reshape(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        # GQA: expand k,v heads to match q heads (graph-preserving repeat)
        if self.n_rep > 1:
            k = k.repeat(self.n_rep, axis=1)
            v = v.repeat(self.n_rep, axis=1)
        
        # Scaled dot-product attention
        attn_out = ops.scaled_dot_product_attention(q, k, v, mask=mask, is_causal=is_causal)
        
        # Reshape and project
        attn_out = attn_out.transpose(1, 2).reshape(B, L, -1)
        return self.wo(attn_out)


class TransformerBlock(Module):
    """
    Pre-norm Transformer block with SwiGLU FFN.
    
    Architecture (LLaMA-style):
    x = x + attn(rms_norm(x))
    x = x + ffn(rms_norm(x))
    """
    
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int = None,
                 ff_dim: int = None, dropout: float = 0.0):
        super().__init__()
        ff_dim = ff_dim or int(d_model * 8 / 3)  # SwiGLU ratio
        # Round ff_dim to nearest multiple of 64 for alignment
        ff_dim = ((ff_dim + 63) // 64) * 64
        
        self.attn_norm = RMSNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, dropout)
        self.ffn_norm = RMSNorm(d_model)
        
        # SwiGLU FFN: gate, up, down
        self.w_gate = Linear(d_model, ff_dim, bias=False)
        self.w_up = Linear(d_model, ff_dim, bias=False)
        self.w_down = Linear(ff_dim, d_model, bias=False)
        self.silu = SiLU()
    
    def forward(self, x: Tensor, mask: Tensor = None, is_causal: bool = False) -> Tensor:
        # Attention with residual
        h = self.attn_norm(x)
        h = self.attn(h, mask=mask, is_causal=is_causal)
        x = x + h
        
        # SwiGLU FFN with residual
        h = self.ffn_norm(x)
        x = x + self.w_down(self.silu(self.w_gate(h)) * self.w_up(h))
        
        return x
