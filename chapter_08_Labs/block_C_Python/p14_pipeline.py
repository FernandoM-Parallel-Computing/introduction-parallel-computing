# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 8. Parallel Computing Labs
# Section: 8.4.4. Lab 14: A three-stage producer-consumer pipeline
# Listing 8.14 (repository: introduction-parallel-computing)

# p14_pipeline.py - Lab 14: three-stage pipeline with processes and queues:
# generate numbers -> filter primes -> accumulate statistics
import multiprocessing as mp
import time

END = None


def generate(output, n):
    for x in range(2, n):
        output.put(x)
    output.put(END)


def filter_primes(input_q, output):
    while (x := input_q.get()) is not END:
        if all(x % d for d in range(2, int(x ** 0.5) + 1)):
            output.put(x)
    output.put(END)


def accumulate(input_q, result):
    count, total, largest = 0, 0, 0
    while (x := input_q.get()) is not END:
        count, total, largest = count + 1, total + x, max(largest, x)
    result.put((count, total, largest))


if __name__ == "__main__":
    n = 200_000
    q1, q2, res = mp.Queue(maxsize=1000), mp.Queue(maxsize=1000), mp.Queue()
    stages = [mp.Process(target=generate, args=(q1, n)),
              mp.Process(target=filter_primes, args=(q1, q2)),
              mp.Process(target=accumulate, args=(q2, res))]
    t0 = time.perf_counter()
    for s in stages:
        s.start()
    count, total, largest = res.get()
    for s in stages:
        s.join()
    print(f"Primes < {n}: {count}, sum {total}, largest {largest} "
          f"({time.perf_counter() - t0:.2f} s)")
