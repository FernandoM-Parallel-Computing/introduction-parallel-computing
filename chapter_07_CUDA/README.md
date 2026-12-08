# Chapter 7. GPU Programming with CUDA

CUDA programs to run on Google Colab with a free Tesla T4 GPU (Appendix, Section A.5). They are all also in the Colab notebook: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FernandoM-Parallel-Computing/introduction-parallel-computing/blob/main/colab/CUDA_Labs_Colab.ipynb)

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 7.1 | 7.3.3. The first program: hello from the GPU | [`hello_cuda.cu`](hello_cuda.cu) | First CUDA program: a kernel executed by 8 threads organised in 2 blocks |
| Listing 7.3 | 7.3.4. Querying the GPU's characteristics | [`gpu_info.cu`](gpu_info.cu) | Querying the main characteristics of the GPU |
| Listing 7.4 | 7.4.1. Explicit memory: cudaMalloc and cudaMemcpy | [`vector_add.cu`](vector_add.cu) | Adding two vectors of 16 million elements on the GPU, with error checking and separate measurement of the copies and the kernel |
| Listing 7.5 | 7.4.3. Unified memory | [`saxpy_unified.cu`](saxpy_unified.cu) | SAXPY with unified memory: the same pointers are used on the CPU and on the GPU |
| Listing 7.6 | 7.6.1. Parallel reduction with shared memory | [`reduction.cu`](reduction.cu) | Summing a vector with a tree reduction in shared memory per block and a final sum of the partial results on the CPU |
| Listing 7.7 | 7.6.2. Naive and tiled matrix multiplication | [`matmul_cuda.cu`](matmul_cuda.cu) | Product of 1024 × 1024 matrices on the GPU with a naive kernel and a tiled kernel using shared memory, with verification of the results |
| Listing 7.8 | 7.7. CUDA from Python: CuPy and Numba | [`cupy_saxpy.py`](cupy_saxpy.py) | SAXPY with NumPy on the CPU and with CuPy on the GPU, with time measurement and verification of the result |
| Listing 7.9 | 7.7. CUDA from Python: CuPy and Numba | [`numba_saxpy.py`](numba_saxpy.py) | SAXPY kernel written in Python and compiled for the GPU with Numba |

## How to compile and run

**hello_cuda.cu**
```
Google Colab (T4 GPU): a %%writefile hello_cuda.cu cell, then !nvcc -arch=sm_75 hello_cuda.cu -o hello_cuda && ./hello_cuda
```

**gpu_info.cu**
```
Google Colab (T4 GPU): a %%writefile gpu_info.cu cell, then !nvcc -arch=sm_75 gpu_info.cu -o gpu_info && ./gpu_info
```

**vector_add.cu**
```
Google Colab (T4 GPU): a %%writefile vector_add.cu cell, then !nvcc -arch=sm_75 vector_add.cu -o vector_add && ./vector_add
```

**saxpy_unified.cu**
```
Google Colab (T4 GPU): a %%writefile saxpy_unified.cu cell, then !nvcc -arch=sm_75 saxpy_unified.cu -o saxpy_unified && ./saxpy_unified
```

**reduction.cu**
```
Google Colab (T4 GPU): a %%writefile reduction.cu cell, then !nvcc -arch=sm_75 reduction.cu -o reduction && ./reduction
```

**matmul_cuda.cu**
```
Google Colab (T4 GPU): a %%writefile matmul_cuda.cu cell, then !nvcc -arch=sm_75 matmul_cuda.cu -o matmul_cuda && ./matmul_cuda
```

**cupy_saxpy.py**
```
Google Colab with a T4 GPU: !python cupy_saxpy.py
```

**numba_saxpy.py**
```
Google Colab with a T4 GPU: !python numba_saxpy.py
```
