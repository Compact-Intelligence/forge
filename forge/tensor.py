"""
Forge Tensor — the core data structure with automatic differentiation.

Design principles:
- NumPy-backed storage (portable, BLAS-accelerated on all arches)
- Reverse-mode autograd with dynamic computation graphs
- No GPU dependencies — CPU-first, zero-cost abstractions
- Python-level ops that dispatch to optimized NumPy/OpenBLAS
"""

from __future__ import annotations
import numpy as np
from typing import Optional, Union, List, Tuple, Any
from forge.device import auto_device


# Type aliases
Scalar = Union[int, float, np.integer, np.floating]
ArrayLike = Union[np.ndarray, list, tuple, "Tensor"]


class Tensor:
    """
    Multi-dimensional array with automatic differentiation.
    
    Usage:
        x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        y = (x * x).sum()
        y.backward()
        print(x.grad)  # [2.0, 4.0, 6.0]
    """
    
    __slots__ = (
        "_data", "_grad", "_requires_grad", "_backward_fn",
        "_prev", "_shape", "_dtype", "_name"
    )
    
    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        _children: Tuple["Tensor", ...] = (),
        _backward_fn: Optional[callable] = None,
        dtype: Optional[np.dtype] = None,
        name: str = "",
    ):
        if isinstance(data, Tensor):
            self._data = data._data.copy()
        elif isinstance(data, np.ndarray):
            self._data = data.astype(dtype or np.float32)
        else:
            self._data = np.array(data, dtype=dtype or np.float32)
        
        self._requires_grad = requires_grad
        self._grad: Optional[np.ndarray] = None
        self._backward_fn = _backward_fn
        self._prev: list[Tensor] = list(_children)  # list, not set (Tensor is unhashable)
        self._shape = self._data.shape
        self._dtype = self._data.dtype
        self._name = name
    
    # ─── Properties ───────────────────────────────────────────────
    
    @property
    def data(self) -> np.ndarray:
        return self._data
    
    @data.setter
    def data(self, value: np.ndarray):
        self._data = value
        self._shape = value.shape
        self._dtype = value.dtype
    
    @property
    def grad(self) -> Optional[np.ndarray]:
        return self._grad
    
    @property
    def requires_grad(self) -> bool:
        return self._requires_grad
    
    @requires_grad.setter
    def requires_grad(self, value: bool):
        self._requires_grad = value
    
    @property
    def shape(self) -> tuple:
        return self._shape
    
    @property
    def dtype(self) -> np.dtype:
        return self._dtype
    
    @property
    def ndim(self) -> int:
        return self._data.ndim
    
    @property
    def T(self) -> "Tensor":
        return self.transpose()
    
    def size(self, dim: Optional[int] = None):
        if dim is not None:
            return self._shape[dim]
        return self._shape
    
    def numel(self) -> int:
        return self._data.size
    
    def item(self) -> Scalar:
        return self._data.item()
    
    def numpy(self) -> np.ndarray:
        return self._data
    
    def detach(self) -> "Tensor":
        """Return a new tensor detached from the computation graph."""
        return Tensor(self._data.copy(), requires_grad=False)
    
    # ─── Gradient Management ──────────────────────────────────────
    
    def zero_grad(self):
        self._grad = None
    
    def _accumulate_grad(self, grad: np.ndarray):
        """Accumulate gradient (handles in-place operations)."""
        if self._grad is None:
            self._grad = grad.copy()
        else:
            self._grad = self._grad + grad
    
    # ─── Backward (Reverse-mode AD) ──────────────────────────────
    
    def backward(self, gradient: Optional["Tensor"] = None):
        """
        Reverse-mode automatic differentiation.
        Computes gradients for all tensors with requires_grad=True
        in the computation graph that produced this tensor.
        """
        # Build topological order (BFS-friendly, handles DAGs)
        topo: list[Tensor] = []
        visited: set[int] = set()
        
        def _build_topo(t: Tensor):
            tid = id(t)
            if tid in visited:
                return
            visited.add(tid)
            for child in t._prev:
                _build_topo(child)
            topo.append(t)
        
        _build_topo(self)
        
        # Seed gradient
        if gradient is None:
            if self._data.size != 1:
                raise RuntimeError(
                    "backward() can only be called on scalar tensors. "
                    "Pass a gradient tensor for non-scalar outputs."
                )
            self._grad = np.ones_like(self._data)
        else:
            self._grad = gradient._data
        
        # Reverse pass — propagate gradients in topological order
        for t in reversed(topo):
            if t._backward_fn is not None and t._grad is not None:
                t._backward_fn(t._grad)
    
    # ─── Arithmetic Operations ────────────────────────────────────
    
    def __add__(self, other: Union["Tensor", Scalar]) -> "Tensor":
        other = _ensure_tensor(other)
        out_data = self._data + other._data
        
        def _backward(grad):
            # Broadcast handling: sum over broadcast dims
            if self._requires_grad:
                g = _unbroadcast(grad, self._shape)
                self._accumulate_grad(g)
            if other._requires_grad:
                g = _unbroadcast(grad, other._shape)
                other._accumulate_grad(g)
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad or other._requires_grad,
            _children=(self, other),
            _backward_fn=_backward,
        )
    
    def __radd__(self, other: Scalar) -> "Tensor":
        return self.__add__(other)
    
    def __sub__(self, other: Union["Tensor", Scalar]) -> "Tensor":
        other = _ensure_tensor(other)
        out_data = self._data - other._data
        
        def _backward(grad):
            if self._requires_grad:
                g = _unbroadcast(grad, self._shape)
                self._accumulate_grad(g)
            if other._requires_grad:
                g = _unbroadcast(-grad, other._shape)
                other._accumulate_grad(g)
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad or other._requires_grad,
            _children=(self, other),
            _backward_fn=_backward,
        )
    
    def __rsub__(self, other: Scalar) -> "Tensor":
        other = _ensure_tensor(other)
        return other.__sub__(self)
    
    def __mul__(self, other: Union["Tensor", Scalar]) -> "Tensor":
        other = _ensure_tensor(other)
        out_data = self._data * other._data
        
        def _backward(grad):
            if self._requires_grad:
                g = _unbroadcast(grad * other._data, self._shape)
                self._accumulate_grad(g)
            if other._requires_grad:
                g = _unbroadcast(grad * self._data, other._shape)
                other._accumulate_grad(g)
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad or other._requires_grad,
            _children=(self, other),
            _backward_fn=_backward,
        )
    
    def __rmul__(self, other: Scalar) -> "Tensor":
        return self.__mul__(other)
    
    def __truediv__(self, other: Union["Tensor", Scalar]) -> "Tensor":
        other = _ensure_tensor(other)
        out_data = self._data / other._data
        
        def _backward(grad):
            if self._requires_grad:
                g = _unbroadcast(grad / other._data, self._shape)
                self._accumulate_grad(g)
            if other._requires_grad:
                g = _unbroadcast(grad * (-self._data / (other._data ** 2)), other._shape)
                other._accumulate_grad(g)
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad or other._requires_grad,
            _children=(self, other),
            _backward_fn=_backward,
        )
    
    def __rtruediv__(self, other: Scalar) -> "Tensor":
        other = _ensure_tensor(other)
        return other.__truediv__(self)
    
    def __neg__(self) -> "Tensor":
        out_data = -self._data
        
        def _backward(grad):
            if self._requires_grad:
                self._accumulate_grad(-grad)
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )
    
    def __pow__(self, exponent: Union[int, float]) -> "Tensor":
        assert isinstance(exponent, (int, float)), "Only scalar exponents supported"
        out_data = self._data ** exponent
        
        def _backward(grad):
            if self._requires_grad:
                self._accumulate_grad(grad * exponent * (self._data ** (exponent - 1)))
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )
    
    # ─── Matrix Operations ────────────────────────────────────────
    
    def matmul(self, other: "Tensor") -> "Tensor":
        """Matrix multiplication (dispatches to OpenBLAS via NumPy).
        
        Supports batched matmul with broadcasting:
        - (m, k) @ (k, n) -> (m, n)
        - (b, m, k) @ (k, n) -> (b, m, n)   [broadcast over batch]
        - (b, m, k) @ (b, k, n) -> (b, m, n) [batched]
        """
        out_data = self._data @ other._data
        self_shape = self._shape
        other_shape = other._shape

        def _backward(grad):
            if self._requires_grad:
                # grad @ other.T
                g = grad @ np.swapaxes(other._data, -2, -1)
                g = _unbroadcast(g, self_shape)
                self._accumulate_grad(g)
            if other._requires_grad:
                # self.T @ grad
                g = np.swapaxes(self._data, -2, -1) @ grad
                g = _unbroadcast(g, other_shape)
                other._accumulate_grad(g)

        return Tensor(
            out_data,
            requires_grad=self._requires_grad or other._requires_grad,
            _children=(self, other),
            _backward_fn=_backward,
        )
    
    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self.matmul(other)
    
    def transpose(self, *axes: int) -> "Tensor":
        if not axes:
            # Default: reverse all axes (like numpy .T)
            perm = tuple(range(self.ndim - 1, -1, -1))
        elif len(axes) == 2:
            # swap two specific axes (like np.swapaxes)
            a, b = axes
            # Normalize negative axes
            if a < 0: a += self.ndim
            if b < 0: b += self.ndim
            perm = list(range(self.ndim))
            perm[a], perm[b] = perm[b], perm[a]
            perm = tuple(perm)
        else:
            perm = tuple(axes)
        out_data = np.transpose(self._data, perm)
        
        def _backward(grad):
            if self._requires_grad:
                # Inverse permutation
                inv_perm = [0] * len(perm)
                for i, p in enumerate(perm):
                    inv_perm[p] = i
                self._accumulate_grad(np.transpose(grad, inv_perm))
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )
    
    def repeat(self, repeats: int, axis: int) -> "Tensor":
        """Repeat elements along an axis (graph-preserving, for GQA expand)."""
        out_data = np.repeat(self._data, repeats, axis=axis)
        self_shape = self._shape
        self_axis = axis

        def _backward(grad):
            if self._requires_grad:
                # Sum the repeated gradients back to original shape
                # grad has shape with axis dim = self_shape[axis] * repeats
                # We need to sum every `repeats` consecutive slices along axis
                orig_size = self_shape[self_axis]
                g = grad.reshape(
                    *grad.shape[:self_axis],
                    orig_size, repeats,
                    *grad.shape[self_axis + 1:]
                ).sum(axis=self_axis + 1)
                self._accumulate_grad(g)

        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )

    def masked_fill(self, mask: "Tensor", value: float) -> "Tensor":
        """Fill elements where mask is True with value (graph-preserving)."""
        mask_bool = mask._data.astype(bool)
        out_data = np.where(mask_bool, value, self._data)

        def _backward(grad):
            if self._requires_grad:
                # Gradient only flows through unmasked positions
                self._accumulate_grad(grad * (~mask_bool).astype(grad.dtype))

        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )

    def reshape(self, *shape: int) -> "Tensor":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        out_data = self._data.reshape(shape)
        orig_shape = self._shape
        
        def _backward(grad):
            if self._requires_grad:
                self._accumulate_grad(grad.reshape(orig_shape))
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )
    
    # ─── Reduction Operations ─────────────────────────────────────
    
    def sum(self, axis=None, keepdims=False) -> "Tensor":
        out_data = self._data.sum(axis=axis, keepdims=keepdims)
        self_shape = self._shape
        
        def _backward(grad):
            if self._requires_grad:
                # Broadcast grad back to original shape
                g = grad
                if not keepdims and axis is not None:
                    g = np.expand_dims(g, axis=axis)
                elif not keepdims and axis is None:
                    g = grad.reshape(())  # scalar
                g = np.broadcast_to(g, self_shape).copy()
                self._accumulate_grad(g)
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )
    
    def mean(self, axis=None, keepdims=False) -> "Tensor":
        n = self._data.size if axis is None else self._shape[axis] if isinstance(axis, int) else 1
        for a in ([axis] if isinstance(axis, int) else (axis or [])):
            n = self._shape[a]
        out_data = self._data.mean(axis=axis, keepdims=keepdims)
        self_shape = self._shape
        
        def _backward(grad):
            if self._requires_grad:
                g = grad
                if not keepdims and axis is not None:
                    g = np.expand_dims(g, axis=axis)
                elif not keepdims and axis is None:
                    g = grad.reshape(())
                g = np.broadcast_to(g, self_shape).copy() / n
                self._accumulate_grad(g)
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )
    
    def max(self, axis=None, keepdims=False) -> "Tensor":
        out_data = self._data.max(axis=axis, keepdims=keepdims)
        self_shape = self._shape
        
        def _backward(grad):
            if self._requires_grad:
                g = grad
                if not keepdims and axis is not None:
                    g = np.expand_dims(g, axis=axis)
                elif not keepdims and axis is None:
                    g = grad.reshape(())
                # Gradient only flows through max positions
                mask = (self._data == np.broadcast_to(
                    self._data.max(axis=axis, keepdims=True), self_shape
                )).astype(g.dtype)
                # Distribute grad equally among tied max positions
                g = np.broadcast_to(g, self_shape) * mask
                count = mask.sum(axis=axis, keepdims=True)
                g = g / np.broadcast_to(count, self_shape)
                self._accumulate_grad(g.copy())
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )
    
    # ─── Indexing ─────────────────────────────────────────────────
    
    def __getitem__(self, key) -> "Tensor":
        out_data = self._data[key]
        
        def _backward(grad):
            if self._requires_grad:
                full_grad = np.zeros_like(self._data)
                np.add.at(full_grad, key, grad)
                self._accumulate_grad(full_grad)
        
        return Tensor(
            out_data,
            requires_grad=self._requires_grad,
            _children=(self,),
            _backward_fn=_backward,
        )
    
    def __setitem__(self, key, value):
        if isinstance(value, Tensor):
            self._data[key] = value._data
        else:
            self._data[key] = value
    
    # ─── Comparison (no gradient) ─────────────────────────────────
    
    def __lt__(self, other): return Tensor(self._data < _ensure_tensor(other)._data)
    def __le__(self, other): return Tensor(self._data <= _ensure_tensor(other)._data)
    def __gt__(self, other): return Tensor(self._data > _ensure_tensor(other)._data)
    def __ge__(self, other): return Tensor(self._data >= _ensure_tensor(other)._data)
    def __eq__(self, other): return Tensor(self._data == _ensure_tensor(other)._data)
    def __ne__(self, other): return Tensor(self._data != _ensure_tensor(other)._data)
    
    # ─── Representations ──────────────────────────────────────────
    
    def __repr__(self) -> str:
        grad_str = f", requires_grad=True" if self._requires_grad else ""
        return f"Tensor({self._data}{grad_str})"
    
    def __len__(self) -> int:
        return len(self._data)
    
    def __bool__(self) -> bool:
        return bool(self._data)
    
    # ─── Type Conversions ─────────────────────────────────────────
    
    def float(self) -> "Tensor":
        return Tensor(self._data.astype(np.float32), requires_grad=self._requires_grad)
    
    def long(self) -> "Tensor":
        return Tensor(self._data.astype(np.int64), requires_grad=False)
    
    def half(self) -> "Tensor":
        return Tensor(self._data.astype(np.float16), requires_grad=False)
    
    def to(self, dtype) -> "Tensor":
        return Tensor(self._data.astype(dtype), requires_grad=self._requires_grad)


# ─── Helper Functions ─────────────────────────────────────────────

def _ensure_tensor(x: Union["Tensor", Scalar, np.ndarray]) -> "Tensor":
    """Convert scalars and arrays to Tensor if needed."""
    if isinstance(x, Tensor):
        return x
    return Tensor(x, requires_grad=False)


def _unbroadcast(grad: np.ndarray, target_shape: tuple) -> np.ndarray:
    """
    Sum out broadcast dimensions to match target shape.
    E.g., if grad is (3, 4) and target is (4,), sum over axis 0.
    """
    if grad.shape == target_shape:
        return grad
    
    # Handle scalar target
    if target_shape == ():
        return grad.sum()
    
    # Pad target shape with leading 1s
    ndim_diff = len(grad.shape) - len(target_shape)
    padded_shape = (1,) * ndim_diff + target_shape
    
    # Sum over dims that were broadcast
    axes_to_sum = []
    for i, (g, t) in enumerate(zip(grad.shape, padded_shape)):
        if t == 1 and g != 1:
            axes_to_sum.append(i)
    
    if axes_to_sum:
        grad = grad.sum(axis=tuple(axes_to_sum), keepdims=True)
    
    # Remove extra leading dims
    if ndim_diff > 0:
        grad = grad.reshape(target_shape)
    elif grad.shape != target_shape:
        grad = grad.reshape(target_shape)
    
    return grad


# ─── Factory Functions ─────────────────────────────────────────────

def tensor(data, requires_grad: bool = False, dtype=None) -> Tensor:
    """Create a tensor from data."""
    return Tensor(data, requires_grad=requires_grad, dtype=dtype)


def zeros(*shape, requires_grad: bool = False, dtype=np.float32) -> Tensor:
    return Tensor(np.zeros(shape, dtype=dtype), requires_grad=requires_grad)


def ones(*shape, requires_grad: bool = False, dtype=np.float32) -> Tensor:
    return Tensor(np.ones(shape, dtype=dtype), requires_grad=requires_grad)


def randn(*shape, requires_grad: bool = False, dtype=np.float32) -> Tensor:
    return Tensor(np.random.randn(*shape).astype(dtype), requires_grad=requires_grad)


def rand(*shape, requires_grad: bool = False, dtype=np.float32) -> Tensor:
    return Tensor(np.random.rand(*shape).astype(dtype), requires_grad=requires_grad)


def full(shape, fill_value, requires_grad: bool = False, dtype=np.float32) -> Tensor:
    return Tensor(np.full(shape, fill_value, dtype=dtype), requires_grad=requires_grad)


def arange(start, stop=None, step=1, dtype=np.float32) -> Tensor:
    return Tensor(np.arange(start, stop, step, dtype=dtype), requires_grad=False)


def linspace(start, stop, num=50, dtype=np.float32) -> Tensor:
    return Tensor(np.linspace(start, stop, num, dtype=dtype), requires_grad=False)


def from_numpy(arr: np.ndarray, requires_grad: bool = False) -> Tensor:
    """Create a tensor from a NumPy array (shares memory when possible)."""
    return Tensor(arr, requires_grad=requires_grad)


def cat(tensors: list[Tensor], axis: int = 0) -> Tensor:
    """Concatenate tensors along an axis."""
    requires_grad = any(t.requires_grad for t in tensors)
    out_data = np.concatenate([t.data for t in tensors], axis=axis)
    shapes = [t.shape for t in tensors]
    
    def _backward(grad):
        splits = np.cumsum([s[axis] for s in shapes[:-1]])
        grads = np.split(grad, splits, axis=axis)
        for t, g in zip(tensors, grads):
            if t.requires_grad:
                t._accumulate_grad(g)
    
    return Tensor(out_data, requires_grad=requires_grad,
                  _children=tuple(tensors), _backward_fn=_backward)


def stack(tensors: list[Tensor], axis: int = 0) -> Tensor:
    """Stack tensors along a new axis."""
    requires_grad = any(t.requires_grad for t in tensors)
    out_data = np.stack([t.data for t in tensors], axis=axis)
    shapes = [t.shape for t in tensors]
    
    def _backward(grad):
        grads = np.split(grad, len(tensors), axis=axis)
        for t, g in zip(tensors, grads):
            if t.requires_grad:
                t._accumulate_grad(g.squeeze(axis))
    
    return Tensor(out_data, requires_grad=requires_grad,
                  _children=tuple(tensors), _backward_fn=_backward)
