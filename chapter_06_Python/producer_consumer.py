# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.3.1. Queues: the producer-consumer pattern
# Listing 6.4 (repository: introduction-parallel-computing)

# producer_consumer.py - Communication between processes with Queue
import time
import multiprocessing as mp

END = None                                   # termination sentinel


def producer(queue, n, consumers):
    for i in range(1, n + 1):
        queue.put(i)                         # sends an item to the queue
    for _ in range(consumers):
        queue.put(END)                       # one sentinel per consumer


def consumer(queue, results, ident):
    total = 0
    while True:
        item = queue.get()                   # blocks if the queue is empty
        if item is END:
            break
        time.sleep(0.002)                    # simulates processing the item
        total += item * item
    results.put((ident, total))


if __name__ == "__main__":
    n, c = 600, 3
    queue, results = mp.Queue(), mp.Queue()
    prod = mp.Process(target=producer, args=(queue, n, c))
    cons = [mp.Process(target=consumer, args=(queue, results, k))
            for k in range(c)]
    for p in [prod] + cons:
        p.start()
    partials = [results.get() for _ in range(c)]   # collect before join
    for p in [prod] + cons:
        p.join()
    for ident, s in sorted(partials):
        print(f"Consumer {ident}: partial sum = {s}")
    total = sum(s for _, s in partials)
    expected = n * (n + 1) * (2 * n + 1) // 6
    print(f"Sum of squares 1..{n} = {total} (expected {expected})")
