# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 7. GPU Programming with CUDA
# Section: 7.7. CUDA from Python: CuPy and Numba
# Listing 7.9 (repository: introduction-parallel-computing)

"""numba_saxpy.py - A CUDA kernel written in Python with Numba. In Colab,
install CUDA support first if necessary: !pip install numba-cuda"""
import numpy as np
from numba import cuda


@cuda.jit                                  # compiled for the GPU
def saxpy(a, x, y):
    i = cuda.grid(1)                       # blockIdx.x*blockDim.x+threadIdx.x
    if i < x.size:
        y[i] = a * x[i] + y[i]


n = 1 << 24
d_x = cuda.to_device(np.ones(n, dtype=np.float32))      # CPU -> GPU
d_y = cuda.to_device(np.full(n, 2.0, dtype=np.float32))
threads = 256
blocks = (n + threads - 1) // threads
saxpy[blocks, threads](np.float32(3.0), d_x, d_y)       # <<<blocks, threads>>>
cuda.synchronize()
y = d_y.copy_to_host()                                   # GPU -> CPU
print(f"{blocks} blocks of {threads} threads; y[0] = {y[0]}, "
      f"all equal to 5: {bool(np.all(y == 5.0))}")
