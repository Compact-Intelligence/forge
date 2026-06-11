"""
Device detection and architecture profiling.

Auto-detects CPU features (NEON, SSE, AVX, VSX), optimal thread count,
cache sizes, and OpenBLAS availability. No GPU assumptions — CPU-first.
"""

import os
import sys
import struct
import platform
import ctypes
import ctypes.util
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CPUInfo:
    """Detailed CPU architecture information for optimization dispatch."""
    arch: str                    # e.g. "aarch64", "x86_64", "riscv64"
    vendor: str                  # e.g. "ARM", "GenuineIntel", "AMD"
    features: list[str] = field(default_factory=list)
    num_cores: int = 1
    optimal_threads: int = 1     # training threads (leave 1 for OS/IO)
    l2_cache_kb: int = 0
    l3_cache_kb: int = 0
    has_neon: bool = False
    has_sse2: bool = False
    has_avx: bool = False
    has_avx2: bool = False
    has_avx512: bool = False
    has_vsx: bool = False        # PowerPC SIMD
    has_fp16: bool = False       # hardware FP16 compute
    has_bf16: bool = False       # hardware BF16 compute
    has_dotprod: bool = False    # ARM dot product
    has_openblas: bool = False
    openblas_threads: int = 1
    ptr_size: int = 8            # pointer size in bytes


def _detect_linux_cpuinfo() -> dict:
    """Parse /proc/cpuinfo on Linux."""
    info = {"features": [], "model": "unknown", "cores": 1}
    try:
        with open("/proc/cpuinfo", "r") as f:
            cores = set()
            for line in f:
                line = line.strip()
                if line.startswith("processor"):
                    cores.add(line.split(":")[-1].strip())
                elif line.startswith("model name") or line.startswith("Model"):
                    info["model"] = line.split(":")[-1].strip()
                elif line.startswith("Features") or line.startswith("flags"):
                    info["features"] = line.split(":")[-1].strip().split()
            info["cores"] = len(cores) if cores else 1
    except (FileNotFoundError, PermissionError):
        pass
    return info


def _detect_linux_lscpu() -> dict:
    """Parse lscpu output on Linux."""
    info = {"l2_cache": 0, "l3_cache": 0, "threads_per_core": 1}
    try:
        import subprocess
        result = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5)
        for line in result.stdout.splitlines():
            if "L2 cache" in line:
                val = line.split(":")[-1].strip()
                # e.g. "512K" or "1M"
                info["l2_cache"] = _parse_cache_str(val)
            elif "L3 cache" in line:
                val = line.split(":")[-1].strip()
                info["l3_cache"] = _parse_cache_str(val)
            elif "Thread(s) per core" in line:
                info["threads_per_core"] = int(line.split(":")[-1].strip())
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return info


def _parse_cache_str(s: str) -> int:
    """Parse cache size string like '512K' or '1M' to KB."""
    s = s.strip().upper()
    if s.endswith("K"):
        return int(s[:-1])
    elif s.endswith("M"):
        return int(s[:-1]) * 1024
    return 0


def _check_openblas() -> tuple[bool, int]:
    """Check if OpenBLAS is available and how many threads it uses."""
    lib_path = ctypes.util.find_library("openblas")
    if lib_path is None:
        # Try common names
        for name in ["libopenblas.so", "libopenblas.so.0", "libopenblas.dylib"]:
            try:
                lib = ctypes.CDLL(name)
                return True, _get_openblas_threads(lib)
            except OSError:
                continue
        return False, 1

    try:
        lib = ctypes.CDLL(lib_path)
        return True, _get_openblas_threads(lib)
    except OSError:
        return False, 1


def _get_openblas_threads(lib) -> int:
    """Get current OpenBLAS thread count."""
    try:
        lib.openblas_get_num_threads.restype = ctypes.c_int
        lib.openblas_get_num_threads.argtypes = []
        return lib.openblas_get_num_threads()
    except AttributeError:
        return 1


def _set_openblas_threads(lib, n: int):
    """Set OpenBLAS thread count."""
    try:
        lib.openblas_set_num_threads.argtypes = [ctypes.c_int]
        lib.openblas_set_num_threads(n)
    except AttributeError:
        pass


def cpu_info() -> CPUInfo:
    """
    Detect CPU capabilities and return a CPUInfo struct.
    
    This is the foundation for all architecture-aware dispatch decisions.
    """
    machine = platform.machine().lower()
    info_data = _detect_linux_cpuinfo()
    lscpu_data = _detect_linux_lscpu()
    has_blas, blas_threads = _check_openblas()

    features = info_data.get("features", [])

    info = CPUInfo(
        arch=machine,
        vendor=_detect_vendor(machine, info_data.get("model", "")),
        features=features,
        num_cores=info_data.get("cores", os.cpu_count() or 1),
        optimal_threads=max(1, (os.cpu_count() or 1) - 1),
        l2_cache_kb=lscpu_data.get("l2_cache", 0),
        l3_cache_kb=lscpu_data.get("l3_cache", 0),
        has_neon="neon" in features or "asimd" in features,
        has_sse2="sse2" in features,
        has_avx="avx" in features,
        has_avx2="avx2" in features,
        has_avx512="avx512f" in features,
        has_vsx="vsx" in features,
        has_fp16="fphp" in features or "asimdhp" in features,
        has_bf16="bf16" in features,
        has_dotprod="asimddp" in features,
        has_openblas=has_blas,
        openblas_threads=blas_threads,
        ptr_size=struct.calcsize("P") * 8,
    )

    # ARM Cortex-A76 (Pi 5) — 3 threads optimal (1 for OS)
    if "d0b" in str(info_data.get("model", "")) or machine == "aarch64":
        info.optimal_threads = max(1, info.num_cores - 1)

    return info


def _detect_vendor(machine: str, model: str) -> str:
    """Detect CPU vendor from model string."""
    model_lower = model.lower()
    if "intel" in model_lower or "genuineintel" in model_lower:
        return "Intel"
    elif "amd" in model_lower or "authenticamd" in model_lower:
        return "AMD"
    elif "arm" in model_lower or machine in ("aarch64", "armv7l", "armv8l"):
        return "ARM"
    elif "apple" in model_lower or machine == "arm64":
        return "Apple"
    elif "riscv" in machine:
        return "RISC-V"
    elif "ppc" in machine or "power" in machine:
        return "IBM"
    return "Unknown"


# Singleton — detect once, reuse everywhere
_cached_info: Optional[CPUInfo] = None


def auto_device() -> CPUInfo:
    """Get cached CPU info (auto-detect on first call)."""
    global _cached_info
    if _cached_info is None:
        _cached_info = cpu_info()
    return _cached_info


def configure_blas_threads(n: Optional[int] = None):
    """
    Configure OpenBLAS thread count for optimal training performance.
    
    By default, uses optimal_threads (cores-1) from auto-detection.
    Override with n= to force a specific count.
    """
    info = auto_device()
    target = n if n is not None else info.optimal_threads
    
    # Set OpenBLAS
    if info.has_openblas:
        for name in ["libopenblas.so", "libopenblas.so.0", "libopenblas.dylib"]:
            try:
                lib = ctypes.CDLL(name)
                _set_openblas_threads(lib, target)
                info.openblas_threads = target
                break
            except OSError:
                continue
    
    # Set NumPy threads via env
    os.environ["OPENBLAS_NUM_THREADS"] = str(target)
    os.environ["OMP_NUM_THREADS"] = str(target)
    
    import numpy as np
    try:
        np.show_config()  # numpy manages its own threadpool
    except Exception:
        pass
