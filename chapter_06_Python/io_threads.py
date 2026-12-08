# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.5. Selection criteria: CPU-intensive tasks versus I/O
#   operations
# Listing 6.7 (repository: introduction-parallel-computing)

# io_threads.py - I/O-bound tasks: here threads do speed things up
import time
from concurrent.futures import ThreadPoolExecutor


def download(resource):
    """Simulates a download: the thread waits 0.5 s without using the CPU."""
    time.sleep(0.5)                  # the GIL is released during the wait
    return f"{resource}: {len(resource) * 1024} bytes"


if __name__ == "__main__":
    resources = [f"file_{k:02d}.dat" for k in range(8)]

    t0 = time.perf_counter()
    for r in resources:
        download(r)
    print(f"Sequential:      {time.perf_counter() - t0:.2f} s")

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(download, resources))
    print(f"With 8 threads:  {time.perf_counter() - t0:.2f} s")
    print(results[0])
