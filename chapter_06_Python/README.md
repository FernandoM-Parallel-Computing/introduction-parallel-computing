# Chapter 6. Parallel and Concurrent Computing in Python

Python 3 programs that only use the standard library (multiprocessing, threading, concurrent.futures).

| Listing | Book section | File | Description |
|---|---|---|---|
| Listing 6.1 | 6.1.2. The Global Interpreter Lock (GIL) | [`gil_threads.py`](gil_threads.py) | Comparison between threads and processes in a CPU-bound task |
| Listing 6.2 | 6.2.1. Creating processes with Process | [`processes_basic.py`](processes_basic.py) | Creating three child processes with multiprocessing.Process and waiting for them to finish |
| Listing 6.3 | 6.2.3. Data parallelism with Pool | [`pool_map.py`](pool_map.py) | Counting the prime numbers up to two million with Pool.map and measuring the speedup |
| Listing 6.4 | 6.3.1. Queues: the producer-consumer pattern | [`producer_consumer.py`](producer_consumer.py) | A producer and three consumers communicating through queues, with sentinels to signal the end of the work |
| Listing 6.5 | 6.3.2. Shared memory and locks | [`lock_counter.py`](lock_counter.py) | A race condition on an integer shared among four processes and its correction with a lock |
| Listing 6.6 | 6.4. High-level asynchronous execution with concurrent.futures | [`futures_demo.py`](futures_demo.py) | Submitting tasks of variable duration to a ProcessPoolExecutor and processing the results in order of completion with as_completed |
| Listing 6.7 | 6.5. Selection criteria: CPU-intensive tasks versus I/O operations | [`io_threads.py`](io_threads.py) | I/O-bound tasks: eight simulated downloads, run sequentially and with a pool of eight threads |
| Listing 6.8 | 6.6.1. Computing π with Monte Carlo and a process pool | [`pi_pool.py`](pi_pool.py) | Estimating π with Monte Carlo using a process pool and independent generators |
| Listing 6.9 | 6.6.2. Matrix multiplication by blocks of rows | [`matmul_pool.py`](matmul_pool.py) | Matrix multiplication in pure Python with a process pool, an initializer and cyclic distribution of rows |

## How to compile and run

**gil_threads.py**
```
python gil_threads.py   (python3 on Linux)
```

**processes_basic.py**
```
python processes_basic.py   (python3 on Linux)
```

**pool_map.py**
```
python pool_map.py   (python3 on Linux)
```

**producer_consumer.py**
```
python producer_consumer.py   (python3 on Linux)
```

**lock_counter.py**
```
python lock_counter.py   (python3 on Linux)
```

**futures_demo.py**
```
python futures_demo.py   (python3 on Linux)
```

**io_threads.py**
```
python io_threads.py   (python3 on Linux)
```

**pi_pool.py**
```
python pi_pool.py   (python3 on Linux)
```

**matmul_pool.py**
```
python matmul_pool.py   (python3 on Linux)
```
