# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 6. Parallel and Concurrent Computing in Python
# Section: 6.2.1. Creating processes with Process
# Listing 6.2 (repository: introduction-parallel-computing)

# processes_basic.py - Explicit creation of processes with Process
import os
import multiprocessing as mp


def greet(name, repetitions):
    for i in range(repetitions):
        print(f"[{name}] PID {os.getpid()} (parent {os.getppid()}): "
              f"message {i}")


if __name__ == "__main__":          # essential on Windows (spawn method)
    print(f"Main process: PID {os.getpid()}")
    processes = [mp.Process(target=greet, args=(f"P{k}", 2)) for k in range(3)]
    for p in processes:
        p.start()                   # creates the child process and launches it
    for p in processes:
        p.join()                    # waits for it to finish
    print("All the processes have finished")
