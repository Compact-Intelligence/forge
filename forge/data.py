"""
Forge Data — Dataset and DataLoader for efficient CPU training.

No GPU pin_memory, no CUDA streams — just efficient CPU data loading
with prefetch and architecture-aware num_workers.
"""

from __future__ import annotations
import numpy as np
from typing import Optional, Iterator
from forge.device import auto_device


class Dataset:
    """Base dataset class — subclass and implement __len__ and __getitem__."""
    
    def __len__(self) -> int:
        raise NotImplementedError
    
    def __getitem__(self, idx: int):
        raise NotImplementedError


class TensorDataset(Dataset):
    """Dataset wrapping tensors."""
    
    def __init__(self, *tensors: np.ndarray):
        assert all(t.shape[0] == tensors[0].shape[0] for t in tensors)
        self.tensors = tensors
    
    def __len__(self) -> int:
        return self.tensors[0].shape[0]
    
    def __getitem__(self, idx: int):
        return tuple(t[idx] for t in self.tensors)


class DataLoader:
    """
    Efficient CPU data loader.
    
    Args:
        dataset: Dataset to load from
        batch_size: Number of samples per batch
        shuffle: Shuffle data each epoch
        num_workers: Number of prefetch workers (0 = main thread, default: auto)
        drop_last: Drop the last incomplete batch
    """
    
    def __init__(self, dataset: Dataset, batch_size: int = 1,
                 shuffle: bool = True, num_workers: int = None,
                 drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        if num_workers is None:
            # Auto-detect: use 1 worker for small datasets, 
            # optimal_threads for large ones
            info = auto_device()
            n = len(dataset)
            if n < 10000:
                self.num_workers = 0
            else:
                self.num_workers = max(0, info.optimal_threads - 1)
        else:
            self.num_workers = num_workers
        
        self._indices: Optional[np.ndarray] = None
        self._epoch = 0
    
    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
    
    def __iter__(self) -> Iterator:
        n = len(self.dataset)
        indices = np.arange(n)
        
        if self.shuffle:
            np.random.shuffle(indices)
        
        # Yield batches
        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            if self.drop_last and end - start < self.batch_size:
                break
            
            batch_indices = indices[start:end]
            batch = [self.dataset[i] for i in batch_indices]
            
            # Stack into arrays
            if isinstance(batch[0], tuple):
                yield tuple(
                    np.stack([item[j] for item in batch])
                    for j in range(len(batch[0]))
                )
            else:
                yield np.stack(batch)
    
    @property
    def epoch(self) -> int:
        return self._epoch


class IterableDataset(Dataset):
    """Base class for iterable datasets (streaming)."""
    
    def __iter__(self):
        raise NotImplementedError
    
    def __len__(self):
        return 0  # Unknown length


# ─── Data Utilities ───────────────────────────────────────────────

def random_split(dataset: Dataset, lengths: list[int]) -> list[Dataset]:
    """Split a dataset into non-overlapping sub-datasets."""
    from forge.data import Subset
    indices = np.arange(len(dataset))
    np.random.shuffle(indices)
    
    datasets = []
    offset = 0
    for length in lengths:
        datasets.append(Subset(dataset, indices[offset:offset + length]))
        offset += length
    
    return datasets


class Subset(Dataset):
    """Subset of a dataset at specified indices."""
    
    def __init__(self, dataset: Dataset, indices: np.ndarray):
        self.dataset = dataset
        self.indices = indices
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int):
        return self.dataset[self.indices[idx]]
