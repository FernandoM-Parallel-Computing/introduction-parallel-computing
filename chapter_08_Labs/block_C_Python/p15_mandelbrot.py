# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Chapter 8. Parallel Computing Labs
# Section: 8.4.5. Lab 15: Static and dynamic distribution with
#   Mandelbrot in Python
# Listing 8.15 (repository: introduction-parallel-computing)

# p15_mandelbrot.py - Lab 15: Mandelbrot by rows with Pool, comparing
# static (map) and dynamic (imap_unordered) distribution and saving a PGM
import time
from multiprocessing import Pool, cpu_count

W, H, MAXIT = 600, 400, 500


def row(y):
    ci = -0.4 + 1.6 * y / H                 # asymmetric window: uneven load
    values = bytearray(W)
    for x in range(W):
        cr, zr, zi, k = -2.2 + 3.2 * x / W, 0.0, 0.0, 0
        while k < MAXIT and zr * zr + zi * zi < 4.0:
            zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
            k += 1
        values[x] = 0 if k == MAXIT else 255 - (k * 8) % 256
    return y, bytes(values)


if __name__ == "__main__":
    p = cpu_count()
    with Pool(p) as pool:
        t0 = time.perf_counter()
        rows = pool.map(row, range(H), chunksize=H // p)       # static
        t_sta = time.perf_counter() - t0
        t0 = time.perf_counter()
        # dynamic: small chunks handed to whichever process is free
        rows = list(pool.imap_unordered(row, range(H), chunksize=4))
        t_dyn = time.perf_counter() - t0
    image = dict(rows)                            # y -> row of pixels
    with open("mandelbrot_py.pgm", "wb") as f:
        f.write(f"P5\n{W} {H}\n255\n".encode())
        for y in range(H):
            f.write(image[y])
    print(f"{p} processes: static {t_sta:.2f} s, dynamic {t_dyn:.2f} s")
