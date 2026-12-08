# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.6.2. Matrix multiplication by blocks of rows
# Listing 6.9 (repository: introduction-parallel-computing)

# matmul_pool.py - Matrix multiplication by blocks of rows with Pool
import time
from multiprocessing import Pool, cpu_count

B = None                                      # matrix B in each process


def initialise(matrix_b):
    global B
    B = matrix_b                              # copied once per process


def multiply_rows(rows_a):
    n = len(B)
    result = []
    for row in rows_a:                        # i-k-j order, as in C
        c = [0.0] * n
        for k, a in enumerate(row):
            bk = B[k]
            for j in range(n):
                c[j] += a * bk[j]
        result.append(c)
    return result


if __name__ == "__main__":
    n, p = 300, cpu_count()
    A = [[float(i + j) for j in range(n)] for i in range(n)]
    # B = identity matrix, so the result must be C = A
    Bm = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    t0 = time.perf_counter()
    initialise(Bm)
    C_seq = multiply_rows(A)
    t_seq = time.perf_counter() - t0

    blocks = [A[k::p] for k in range(p)]      # cyclic distribution of rows
    t0 = time.perf_counter()
    with Pool(p, initializer=initialise, initargs=(Bm,)) as pool:
        parts = pool.map(multiply_rows, blocks)
    C = [None] * n
    for k, part in enumerate(parts):          # put the rows back in place
        C[k::p] = part
    t_par = time.perf_counter() - t0
    print(f"n = {n}: correct = {C == A == C_seq}, sequential {t_seq:.2f} s, "
          f"Pool({p}) {t_par:.2f} s, speedup {t_seq / t_par:.2f}")
