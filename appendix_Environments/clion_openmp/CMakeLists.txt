# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Appendix. Installation and Environment Setup Guide
# Section: A.3.2. OpenMP project
# Listing A.2 (repository: introduction-parallel-computing)

cmake_minimum_required(VERSION 3.20)
project(OpenMP_Examples C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fopenmp")

add_executable(OpenMP_Examples main.c)
