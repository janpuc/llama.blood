// Selects the Linux GPU bridge based on which kernel bundle was built.
// Run `bash tools/build_vulkan.sh` for Vulkan (AMD/Intel/NVIDIA/Lavapipe)
// or `bash tools/build_cuda.sh` for NVIDIA CUDA.
#if __has_include("kernels/vulkan/kernels_spv.h")
#include "vulkan_bridge.c"
#else
#include "cuda_bridge.c"
#endif
#include "fabric_bridge.c"
