# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 10. Annotated Solutions
# Section: Python challenges
# Listing 10.9 (repository: introduction-parallel-computing)

# r9_search_threads.py - Challenge 9: searching for a word in many files
# with a pool of threads (a task limited by disk I/O)
import os
import random
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

WORDS = "core thread process message cache memory network task".split()


def create_files(folder, n=200, lines=2000):
    rng = random.Random(1)
    for k in range(n):
        with open(os.path.join(folder, f"f{k:03d}.txt"), "w") as f:
            for _ in range(lines):
                f.write(" ".join(rng.choices(WORDS, k=10)) + "\n")
        if k % 50 == 0:                  # some files contain the key word
            with open(os.path.join(folder, f"f{k:03d}.txt"), "a") as f:
                f.write("here the word parallelism appears\n")


def search(path, word="parallelism"):
    with open(path) as f:
        for num, line in enumerate(f, 1):
            if word in line:
                return os.path.basename(path), num
    return None


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        create_files(folder)
        paths = sorted(os.path.join(folder, x) for x in os.listdir(folder))
        t0 = time.perf_counter()
        seq = [r for r in map(search, paths) if r]
        t_seq = time.perf_counter() - t0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as ex:
            par = [r for r in ex.map(search, paths) if r]
        t_par = time.perf_counter() - t0
    print("Found in:", par, "| equal:", seq == par)
    print(f"Sequential {t_seq:.3f} s, 8 threads {t_par:.3f} s")
