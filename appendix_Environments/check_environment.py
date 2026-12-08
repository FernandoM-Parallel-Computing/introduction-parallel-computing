# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Appendix. Installation and Environment Setup Guide
# Section: A.4. Verifying the installation
# Listing A.4 (repository: introduction-parallel-computing)

# check_environment.py - Checks the Python installation for the labs
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


if __name__ == "__main__":
    print("Python       :", sys.version.split()[0], "-", platform.system())
    print("Cores        :", os.cpu_count())
    with ProcessPoolExecutor() as ex:
        print("Processes OK :", sum(ex.map(square, range(10))) == 285)
    try:
        import numpy
        print("NumPy        :", numpy.__version__, "(optional)")
    except ImportError:
        print("NumPy        : not installed (optional: pip install numpy)")
