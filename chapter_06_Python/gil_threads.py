# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.1.2. The Global Interpreter Lock (GIL)
# Listing 6.1 (repository: introduction-parallel-computing)

# gil_threads.py - Effect of the GIL: threads versus processes on a CPU task
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor


def count_primes(limit):
    """CPU-intensive task: counts the primes smaller than limit."""
    total = 0
    for n in range(2, limit):
        is_prime = True
        d = 2
        while d * d <= n:
            if n % d == 0:
                is_prime = False
                break
            d += 1
        total += is_prime
    return total


def measure(name, executor, jobs):
    t0 = time.perf_counter()
    with executor as ex:
        results = list(ex.map(count_primes, jobs))
    print(f"{name:<20} {time.perf_counter() - t0:6.2f} s  {results[0]}")


if __name__ == "__main__":
    jobs = [100_000] * 4                         # four identical tasks
    t0 = time.perf_counter()
    sequential = [count_primes(x) for x in jobs]
    t = time.perf_counter() - t0
    print(f"{'Sequential':<20} {t:6.2f} s  {sequential[0]}")
    measure("4 threads", ThreadPoolExecutor(max_workers=4), jobs)
    measure("4 processes", ProcessPoolExecutor(max_workers=4), jobs)
