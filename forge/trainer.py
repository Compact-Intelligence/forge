"""
Forge Trainer — Portable training loop with auto-configuration.

Handles the common training pattern:
- Device auto-detection and BLAS threading
- Training loop with periodic evaluation
- Learning rate scheduling
- Checkpointing
- Sample generation
- Progress logging
"""

from __future__ import annotations
import time
import numpy as np
from typing import Optional, Callable
from forge.tensor import Tensor
from forge.device import auto_device, configure_blas_threads
from forge.optim import Optimizer, CosineAnnealingLR


class Trainer:
    """
    Auto-configuring training loop.
    
    Args:
        model: Forge nn.Module
        optimizer: Forge optimizer
        loss_fn: Loss function (logits, targets) -> Tensor
        lr_scheduler: Optional LR scheduler
        max_iters: Maximum training iterations
        warmup_iters: Warmup iterations for scheduler
        eval_interval: Evaluate every N iterations
        log_interval: Print progress every N iterations
        checkpoint_interval: Save checkpoint every N iterations
        checkpoint_path: Path to save checkpoints
        sample_fn: Optional function(iter, model) -> str for sample generation
        sample_interval: Generate samples every N iterations
        max_runtime_s: Safety stop in seconds (0 = no limit)
    """
    
    def __init__(
        self,
        model,
        optimizer: Optimizer,
        loss_fn: Callable,
        lr_scheduler=None,
        max_iters: int = 1000,
        warmup_iters: int = 0,
        eval_interval: int = 100,
        log_interval: int = 10,
        checkpoint_interval: int = 0,
        checkpoint_path: str = "checkpoints",
        sample_fn: Optional[Callable] = None,
        sample_interval: int = 500,
        max_runtime_s: float = 0,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.lr_scheduler = lr_scheduler
        self.max_iters = max_iters
        self.warmup_iters = warmup_iters
        self.eval_interval = eval_interval
        self.log_interval = log_interval
        self.checkpoint_interval = checkpoint_interval
        self.checkpoint_path = checkpoint_path
        self.sample_fn = sample_fn
        self.sample_interval = sample_interval
        self.max_runtime_s = max_runtime_s
        
        # Training state
        self._step = 0
        self._best_loss = float("inf")
        self._start_time = 0
        self._history: list[dict] = []
    
    def train(self, get_batch: Callable, eval_get_batch: Optional[Callable] = None):
        """
        Run the training loop.
        
        Args:
            get_batch: Function(split) -> (x, y) that returns a batch
            eval_get_batch: Optional separate eval batch function
        """
        # Auto-configure BLAS threads
        info = auto_device()
        configure_blas_threads()
        
        self._start_time = time.time()
        print(f"Forge Trainer — {info.arch} ({info.vendor}), {info.num_cores} cores")
        print(f"  BLAS: {'OpenBLAS' if info.has_openblas else 'None'}, "
              f"threads={info.optimal_threads}")
        print(f"  SIMD: {self._simd_str(info)}")
        print(f"  Model: {self.model.num_params():,} parameters")
        print(f"  Training for {self.max_iters} iterations")
        print()
        
        for it in range(self.max_iters):
            self._step = it
            
            # Safety stop
            if self.max_runtime_s > 0:
                elapsed = time.time() - self._start_time
                if elapsed > self.max_runtime_s - 300:  # 5 min buffer
                    self._save_checkpoint("safety_stop")
                    print(f"\n⚠ Safety stop at {elapsed:.0f}s")
                    break
            
            # Get training batch
            x, y = get_batch("train")
            x_tensor = Tensor(x, requires_grad=False)
            y_tensor = Tensor(y, requires_grad=False) if not isinstance(y, np.ndarray) else y
            
            # Forward
            self.model.train()
            logits = self.model(x_tensor)
            loss = self.loss_fn(logits, y_tensor)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (optional — NaN guard)
            self._clip_grads(max_norm=1.0)
            
            # Optimizer step
            self.optimizer.step()
            
            # LR scheduler step
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            
            loss_val = loss.item()
            
            # Log
            if it % self.log_interval == 0:
                elapsed = time.time() - self._start_time
                lr = self.optimizer.lr
                tokens_per_s = 0  # User can compute externally
                print(f"  step {it:5d} | loss {loss_val:.4f} | lr {lr:.2e} | {elapsed:.1f}s")
            
            # Record history
            self._history.append({"step": it, "loss": loss_val, "lr": self.optimizer.lr})
            
            # Evaluation
            if eval_get_batch is not None and it > 0 and it % self.eval_interval == 0:
                self.model.eval()
                ex, ey = eval_get_batch("val")
                ex_t = Tensor(ex, requires_grad=False)
                ey_t = ey if not isinstance(ey, np.ndarray) else ey
                eval_logits = self.model(ex_t)
                eval_loss = self.loss_fn(eval_logits, ey_t)
                eval_val = eval_loss.item()
                print(f"  step {it:5d} | val_loss {eval_val:.4f}", end="")
                if eval_val < self._best_loss:
                    self._best_loss = eval_val
                    self._save_checkpoint("best")
                    print(" ✓ (best)")
                else:
                    print()
                self.model.train()
            
            # Sample generation
            if self.sample_fn is not None and it > 0 and it % self.sample_interval == 0:
                sample = self.sample_fn(it, self.model)
                print(f"  [sample] {sample[:200]}")
            
            # Checkpoint
            if self.checkpoint_interval > 0 and it > 0 and it % self.checkpoint_interval == 0:
                self._save_checkpoint(f"step_{it}")
        
        # Final
        elapsed = time.time() - self._start_time
        print(f"\nTraining complete: {self._step + 1} steps in {elapsed:.1f}s")
        print(f"  Best val loss: {self._best_loss:.4f}")
        
        return self._history
    
    def _clip_grads(self, max_norm: float = 1.0):
        """Gradient clipping by global norm."""
        total_norm_sq = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total_norm_sq += np.sum(p.grad ** 2)
        total_norm = np.sqrt(total_norm_sq)
        
        if total_norm > max_norm:
            scale = max_norm / (total_norm + 1e-6)
            for p in self.model.parameters():
                if p.grad is not None:
                    p._grad = p._grad * scale
    
    def _save_checkpoint(self, tag: str):
        """Save model checkpoint."""
        import os
        os.makedirs(self.checkpoint_path, exist_ok=True)
        path = os.path.join(self.checkpoint_path, f"{tag}.npz")
        self.model.save(path)
    
    def _simd_str(self, info) -> str:
        parts = []
        if info.has_neon: parts.append("NEON")
        if info.has_sse2: parts.append("SSE2")
        if info.has_avx: parts.append("AVX")
        if info.has_avx2: parts.append("AVX2")
        if info.has_avx512: parts.append("AVX512")
        if info.has_vsx: parts.append("VSX")
        if info.has_dotprod: parts.append("DOT")
        if info.has_fp16: parts.append("FP16")
        return "+".join(parts) if parts else "None"
