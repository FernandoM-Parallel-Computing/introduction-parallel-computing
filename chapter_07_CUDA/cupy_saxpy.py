# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 7. GPU Programming with CUDA
# Section: 7.7. CUDA from Python: CuPy and Numba
# Listing 7.8 (repository: introduction-parallel-computing)

"""cupy_saxpy.py - CUDA from Python with CuPy: arrays on the GPU with the
same syntax as NumPy (run in Colab with a GPU runtime)."""
import time
import numpy as np
import cupy as cp

n = 1 << 24
x_cpu = np.random.default_rng(1).random(n, dtype=np.float32)
y_cpu = np.ones(n, dtype=np.float32)

t0 = time.perf_counter()                   # NumPy on the CPU
r_cpu = 3.0 * x_cpu + y_cpu
t_cpu = time.perf_counter() - t0

x = cp.asarray(x_cpu)                      # copy CPU -> GPU
y = cp.asarray(y_cpu)
r = 3.0 * x + y                            # warm-up (compiles the kernels)
cp.cuda.Device().synchronize()
t0 = time.perf_counter()
r = 3.0 * x + y                            # runs on the GPU
cp.cuda.Device().synchronize()             # wait for it to finish
t_gpu = time.perf_counter() - t0

r_back = cp.asnumpy(r)                     # copy GPU -> CPU
print(f"NumPy (CPU): {t_cpu * 1e3:7.2f} ms")
print(f"CuPy (GPU):  {t_gpu * 1e3:7.2f} ms")
print("Equal results:", np.allclose(r_cpu, r_back))
print("Sum on the GPU:", float(r.sum()))   # reductions work too
