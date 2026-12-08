# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.4. High-level asynchronous execution with
#   concurrent.futures
# Listing 6.6 (repository: introduction-parallel-computing)

# futures_demo.py - Asynchronous task submission with concurrent.futures
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def simulate(ident, steps):
    """Task of variable duration: computes pi with 'steps' rectangles."""
    h, s = 1.0 / steps, 0.0
    for i in range(steps):
        x = (i + 0.5) * h
        s += 4.0 / (1.0 + x * x)
    return ident, steps, s * h


if __name__ == "__main__":
    sizes = [3_000_000, 500_000, 2_000_000, 1_000_000]
    t0 = time.perf_counter()
    with ProcessPoolExecutor() as ex:
        futures = [ex.submit(simulate, k, n) for k, n in enumerate(sizes)]
        for fut in as_completed(futures):        # in order of completion
            ident, n, pi = fut.result()
            print(f"t = {time.perf_counter() - t0:5.2f} s  task {ident} "
                  f"({n:>9,} steps): pi = {pi:.10f}")
