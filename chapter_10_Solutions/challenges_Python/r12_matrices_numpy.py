# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 10. Annotated Solutions
# Section: Python challenges
# Listing 10.12 (repository: introduction-parallel-computing)

# r12_matrices_numpy.py - Challenge 12: matrix multiplication in pure Python
# with Pool versus NumPy (if installed; it is optional and free)
import random
import time
from multiprocessing import Pool, cpu_count

B = None


def initialise(b):
    global B
    B = b


def rows(block):
    n = len(B)
    out = []
    for row in block:
        c = [0.0] * n
        for k, a in enumerate(row):
            bk = B[k]
            for j in range(n):
                c[j] += a * bk[j]
        out.append(c)
    return out


if __name__ == "__main__":
    n, p = 300, cpu_count()
    rng = random.Random(0)
    A = [[rng.random() for _ in range(n)] for _ in range(n)]
    Bm = [[rng.random() for _ in range(n)] for _ in range(n)]
    t0 = time.perf_counter()
    with Pool(p, initializer=initialise, initargs=(Bm,)) as pool:
        blocks = [A[n * k // p: n * (k + 1) // p] for k in range(p)]
        C = [r for part in pool.map(rows, blocks) for r in part]
    print(f"Pure Python + Pool({p}): {time.perf_counter() - t0:.3f} s")
    try:
        import numpy as np
        An, Bn = np.array(A), np.array(Bm)
        t0 = time.perf_counter()
        Cn = An @ Bn
        print(f"NumPy (A @ B):         {time.perf_counter() - t0:.4f} s, "
              f"max difference {np.abs(Cn - np.array(C)).max():.1e}")
    except ImportError:
        print("NumPy is not installed (pip install numpy to compare)")
