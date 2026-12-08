# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 10. Annotated Solutions
# Section: Python challenges
# Listing 10.11 (repository: introduction-parallel-computing)

# r11_primes_dynamic.py - Challenge 11: counting primes by intervals with
# dynamic distribution (imap_unordered) and progress shown on screen
import time
from multiprocessing import Pool, cpu_count


def count_primes(interval):
    lo, hi = interval
    total = 0
    for n in range(max(lo, 2), hi):
        if n % 2 == 0 and n != 2:
            continue
        d = 3
        while d * d <= n and n % d:
            d += 2
        total += d * d > n
    return total


if __name__ == "__main__":
    LIMIT, CHUNK = 3_000_000, 100_000
    intervals = [(i, min(i + CHUNK, LIMIT))
                 for i in range(0, LIMIT, CHUNK)]
    t0, total = time.perf_counter(), 0
    with Pool(cpu_count()) as pool:
        results = pool.imap_unordered(count_primes, intervals)
        for k, partial in enumerate(results, 1):
            total += partial
            print(f"\rProgress: {100 * k // len(intervals):3d} %", end="")
    print(f"\nPrimes < {LIMIT}: {total} in {time.perf_counter() - t0:.2f} s")
