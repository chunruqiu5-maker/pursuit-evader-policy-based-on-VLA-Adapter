#include <cuda_runtime.h>
#include <torch/extension.h>

torch::Tensor gpu_to_cpu(torch::Tensor gpu_tensor) {
    // Allocate CPU tensor with same shape/dtype
    auto cpu_tensor = torch::empty_like(gpu_tensor, torch::device(torch::kCPU));
    // cudaMemcpy is a CUDA runtime API call, NOT a kernel.
    // It works on ALL GPU architectures including Blackwell (sm_120).
    cudaMemcpy(cpu_tensor.data_ptr(), gpu_tensor.data_ptr(),
               gpu_tensor.numel() * gpu_tensor.element_size(),
               cudaMemcpyDeviceToHost);
    return cpu_tensor;
}

torch::Tensor cpu_to_gpu(torch::Tensor cpu_tensor, int device_id = 0) {
    cudaSetDevice(device_id);
    auto gpu_tensor = torch::empty_like(cpu_tensor, torch::device(torch::kCUDA));
    cudaMemcpy(gpu_tensor.data_ptr(), cpu_tensor.data_ptr(),
               cpu_tensor.numel() * cpu_tensor.element_size(),
               cudaMemcpyHostToDevice);
    return gpu_tensor;
}

void gpu_to_gpu_sync(torch::Tensor src, torch::Tensor dst) {
    // Copy GPU tensor to existing GPU tensor using cudaMemcpy (DeviceToDevice)
    // This preserves the dst tensor identity (pointer) needed by gymtorch.unwrap_tensor
    cudaSetDevice(src.device().index());
    cudaMemcpy(dst.data_ptr(), src.data_ptr(),
               src.numel() * src.element_size(),
               cudaMemcpyDeviceToDevice);
}

void sync_cpu_to_gpu(torch::Tensor cpu_tensor, torch::Tensor gpu_tensor) {
    // Copy CPU tensor into an existing GPU tensor, preserving its identity
    cudaSetDevice(gpu_tensor.device().index());
    cudaMemcpy(gpu_tensor.data_ptr(), cpu_tensor.data_ptr(),
               cpu_tensor.numel() * cpu_tensor.element_size(),
               cudaMemcpyHostToDevice);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gpu_to_cpu", &gpu_to_cpu, "Copy GPU tensor to CPU using cudaMemcpy (no kernel needed)");
    m.def("cpu_to_gpu", &cpu_to_gpu, "Copy CPU tensor to GPU using cudaMemcpy");
    m.def("gpu_to_gpu_sync", &gpu_to_gpu_sync, "Sync between two GPU tensors using cudaMemcpy");
    m.def("sync_cpu_to_gpu", &sync_cpu_to_gpu, "Copy CPU tensor data into existing GPU tensor");
}
