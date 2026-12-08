# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 8. Parallel Computing Labs
# Section: 8.4.3. Lab 13: Monte Carlo in several dimensions
# Listing 8.13 (repository: introduction-parallel-computing)

# p13_hypersphere.py - Lab 13: volume of a hypersphere by Monte Carlo
# in d dimensions with ProcessPoolExecutor and analysis of the error
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor


def samples_inside(args):
    n, d, seed = args
    rng = random.Random(seed)
    inside = 0
    for _ in range(n):
        if sum(rng.uniform(-1, 1) ** 2 for _ in range(d)) <= 1.0:
            inside += 1
    return inside


def exact_volume(d):                        # V_d = pi^(d/2) / Gamma(d/2 + 1)
    return math.pi ** (d / 2) / math.gamma(d / 2 + 1)


if __name__ == "__main__":
    d, processes = 5, 4
    print(f"d = {d}, exact volume = {exact_volume(d):.5f}")
    for N in (10_000, 100_000, 1_000_000):
        chunks = [(N // processes, d, 100 * N + k) for k in range(processes)]
        t0 = time.perf_counter()
        with ProcessPoolExecutor(processes) as ex:
            inside = sum(ex.map(samples_inside, chunks))
        v = 2 ** d * inside / N                   # fraction * cube volume
        err = abs(v - exact_volume(d))
        print(f"N = {N:>9,}: V ~ {v:.5f}  error = {err:.5f}  "
              f"({time.perf_counter() - t0:.2f} s)")
