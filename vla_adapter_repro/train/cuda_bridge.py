"""
CUDA memory bridge for Blackwell GPU compatibility.

Provides safe GPU↔CPU tensor copy using cudaMemcpy (CUDA runtime API),
which works on ALL GPU architectures including Blackwell (sm_120).

PyTorch 2.4.1 (last Python 3.8 compatible) lacks sm_120 CUDA kernels,
making ANY GPU tensor operation (indexing, clone, etc.) fail.
cudaMemcpy is a driver-level API call that does NOT require compiled kernels.
"""

import os
import torch


def _get_bridge():
    """Lazily load the compiled CUDA memcpy bridge extension."""
    ext_dir = os.path.dirname(os.path.abspath(__file__))
    cpp_path = os.path.join(ext_dir, 'cuda_memcpy_bridge.cpp')

    if not os.path.isfile(cpp_path):
        raise FileNotFoundError(
            f"cuda_memcpy_bridge.cpp not found at {cpp_path}"
        )

    try:
        import sys
        if 'cuda_memcpy_bridge' in sys.modules:
            return sys.modules['cuda_memcpy_bridge']
    except Exception:
        pass

    from torch.utils.cpp_extension import load
    ext = load(
        name='cuda_memcpy_bridge',
        sources=[cpp_path],
        verbose=False,
        extra_include_paths=['/usr/local/cuda-12.1/include'],
        extra_ldflags=['-L/usr/local/cuda-12.1/lib64', '-lcudart'],
    )
    return ext


def gpu_to_cpu(gpu_tensor):
    """Copy any GPU tensor to CPU using cudaMemcpy."""
    if not gpu_tensor.is_cuda:
        return gpu_tensor.clone()
    bridge = _get_bridge()
    return bridge.gpu_to_cpu(gpu_tensor)


def cpu_to_gpu(cpu_tensor, device_id=0):
    """Copy CPU tensor to GPU using cudaMemcpy."""
    if cpu_tensor.is_cuda:
        return cpu_tensor.clone()
    bridge = _get_bridge()
    return bridge.cpu_to_gpu(cpu_tensor, device_id)


def sync_cpu_to_gpu(cpu_tensor, gpu_tensor):
    """Copy CPU tensor data INTO an existing GPU tensor (in-place).
    The GPU tensor retains its identity (pointer), which is essential
    for gymtorch.unwrap_tensor() to find the correct PhysX buffer.
    """
    bridge = _get_bridge()
    bridge.sync_cpu_to_gpu(cpu_tensor, gpu_tensor)
    return gpu_tensor
