# Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
# Appendix. Installation and Environment Setup Guide
# Section: A.3.3. MPI project
# Listing A.3 (repository: introduction-parallel-computing)

cmake_minimum_required(VERSION 3.20)
project(MPI_Examples C)

set(CMAKE_C_STANDARD 11)

find_package(MPI REQUIRED)

add_executable(MPI_Examples main.c)
target_link_libraries(MPI_Examples PRIVATE MPI::MPI_C)

