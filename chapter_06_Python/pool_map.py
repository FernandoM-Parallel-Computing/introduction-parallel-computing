# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.2.3. Data parallelism with Pool
# Listing 6.3 (repository: introduction-parallel-computing)

# pool_map.py - Data parallelism with multiprocessing.Pool
import time
from multiprocessing import Pool, cpu_count


def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


if __name__ == "__main__":
    numbers = range(1, 2_000_001)
    t0 = time.perf_counter()
    total_seq = sum(map(is_prime, numbers))
    t_seq = time.perf_counter() - t0

    t0 = time.perf_counter()
    with Pool(processes=cpu_count()) as pool:        # one process per core
        total_par = sum(pool.map(is_prime, numbers, chunksize=20_000))
    t_par = time.perf_counter() - t0

    print(f"Primes up to 2 million: {total_seq} (sequential), "
          f"{total_par} (Pool)")
    print(f"Sequential: {t_seq:.2f} s   Pool({cpu_count()}): {t_par:.2f} s   "
          f"speedup: {t_seq / t_par:.2f}")
