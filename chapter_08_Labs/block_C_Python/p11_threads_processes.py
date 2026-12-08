# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 8. Parallel Computing Labs
# Section: 8.4.1. Lab 11: Threads versus processes and the GIL
# Listing 8.11 (repository: introduction-parallel-computing)

# p11_threads_processes.py - Lab 11: threads versus processes with CPU
# and I/O tasks, using the same concurrent.futures interface
import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor


def cpu_task(n):
    """Sum of squares in pure Python (CPU-bound)."""
    return sum(i * i for i in range(n))


def io_task(n):
    """Simulates an I/O wait of 0.3 s (the GIL is released)."""
    time.sleep(0.3)
    return n


def measure(function, data, executor=None):
    t0 = time.perf_counter()
    if executor is None:
        list(map(function, data))
    else:
        with executor as ex:
            list(ex.map(function, data))
    return time.perf_counter() - t0


if __name__ == "__main__":
    data = [3_000_000] * 8
    print(f"{'':12}{'sequential':>12}{'8 threads':>12}{'8 processes':>12}")
    for name, f in (("CPU-bound", cpu_task), ("I/O-bound", io_task)):
        t_s = measure(f, data)
        t_t = measure(f, data, ThreadPoolExecutor(8))
        t_p = measure(f, data, ProcessPoolExecutor(8))
        print(f"{name:12}{t_s:11.2f}s{t_t:11.2f}s{t_p:11.2f}s")
