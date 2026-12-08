# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 10. Annotated Solutions
# Section: Python challenges
# Listing 10.10 (repository: introduction-parallel-computing)

# r10_life_pool.py - Challenge 10: Game of Life by strips with Pool.
# Each worker receives its strip and the neighbouring rows (halo).
import random
import time
from multiprocessing import Pool, cpu_count

N, GEN = 200, 50


def strip(args):
    """Computes the new generation of rows [lo, hi) with their halo."""
    rows, lo, hi = args                      # rows = [lo-1, ..., hi]
    new = []
    for i in range(1, hi - lo + 1):
        above, row, below = rows[i - 1], rows[i], rows[i + 1]
        res = []
        for j in range(N):
            le, ri = j - 1, (j + 1) % N      # toroidal side borders
            v = (above[le] + above[j] + above[ri] + row[le] + row[ri]
                 + below[le] + below[j] + below[ri])
            res.append(1 if v == 3 or (row[j] and v == 2) else 0)
        new.append(res)
    return new


def step(grid, pool, p):
    chunks = []
    for k in range(p):
        lo, hi = N * k // p, N * (k + 1) // p
        rows = [grid[(i + N) % N] for i in range(lo - 1, hi + 1)]
        chunks.append((rows, lo, hi))
    return [row for part in pool.map(strip, chunks) for row in part]


if __name__ == "__main__":
    rng = random.Random(3)
    grid = [[1 if rng.random() < 0.25 else 0 for _ in range(N)]
            for _ in range(N)]
    p = cpu_count()
    t0 = time.perf_counter()
    with Pool(p) as pool:
        for _ in range(GEN):
            grid = step(grid, pool, p)
    alive = sum(map(sum, grid))
    t = time.perf_counter() - t0
    print(f"{p} processes: {GEN} generations in {t:.2f} s, "
          f"{alive} live cells")
