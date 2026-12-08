#include <torch/extension.h>
#include "cpu/grid_subsampling/grid_subsampling.h"
#include "pointops/src/knnquery_heap/knnquery_heap_cuda_kernel.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("grid_subsampling", &grid_subsampling, "Grid subsampling (CPU)");
    m.def("knnquery_heap_cuda", &knnquery_heap_cuda, "Heap-based KNN (CUDA)");
}
