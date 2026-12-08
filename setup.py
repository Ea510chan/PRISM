from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

src = 'prism/extensions/'
setup(
    name='prism-registration',
    version='0.1.0',
    packages=find_packages(include=['prism', 'prism.*']),
    ext_modules=[
        CUDAExtension(
            'prism.ext',
            sources=[src + path for path in [
                'pybind.cpp',
                'cpu/grid_subsampling/grid_subsampling.cpp',
                'cpu/grid_subsampling/grid_subsampling_cpu.cpp',
                'extra/cloud/cloud.cpp',
                'pointops/src/knnquery_heap/knnquery_heap_cuda.cpp',
                'pointops/src/knnquery_heap/knnquery_heap_cuda_kernel.cu',
            ]],
            extra_compile_args={'cxx': ['-O2', '-g0'], 'nvcc': ['-O2']},
        ),
        CUDAExtension(
            'prism.knn_ext',
            sources=[src + 'knn/knn.cpp', src + 'knn/knn_kernel.cu'],
            extra_compile_args={'cxx': ['-O2', '-g0'], 'nvcc': ['-O2']},
        ),
    ],
    cmdclass={'build_ext': BuildExtension},
)
