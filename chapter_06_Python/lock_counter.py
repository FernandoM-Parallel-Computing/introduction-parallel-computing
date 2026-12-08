# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.3.2. Shared memory and locks
# Listing 6.5 (repository: introduction-parallel-computing)

# lock_counter.py - Shared memory with Value and mutual exclusion with Lock
import multiprocessing as mp


def increment(counter, times, lock):
    for _ in range(times):
        if lock is None:
            counter.value += 1               # read-add-write: race
        else:
            with lock:                       # critical section
                counter.value += 1


def run(use_lock):
    counter = mp.Value("i", 0, lock=False)   # shared integer, without a lock
    lock = mp.Lock() if use_lock else None
    procs = [mp.Process(target=increment, args=(counter, 50_000, lock))
             for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    return counter.value


if __name__ == "__main__":
    print("Expected:      200000")
    print(f"Without lock:  {run(False)}")
    print(f"With lock:     {run(True)}")
