# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.6.1. Computing π with Monte Carlo and a process pool
# Listing 6.8 (repository: introduction-parallel-computing)

# pi_pool.py - Estimating pi by Monte Carlo with a process Pool
import random
import time
from multiprocessing import Pool, cpu_count


def points_inside(args):
    """Generates n points with its own generator; counts those in the circle."""
    n, seed = args
    rng = random.Random(seed)                 # private generator per process
    inside = 0
    for _ in range(n):
        x, y = rng.random(), rng.random()
        if x * x + y * y <= 1.0:
            inside += 1
    return inside


if __name__ == "__main__":
    N = 8_000_000
    p = cpu_count()
    chunks = [(N // p, 1000 + k) for k in range(p)]   # a different seed each
    t0 = time.perf_counter()
    with Pool(p) as pool:
        total = sum(pool.map(points_inside, chunks))
    pi = 4.0 * total / (N // p * p)
    print(f"pi ~ {pi:.5f} with {p} processes in "
          f"{time.perf_counter() - t0:.2f} s")
