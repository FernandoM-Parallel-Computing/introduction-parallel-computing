/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.5. Runtime routines and environment variables
   Listing 5.9 (repository: introduction-parallel-computing) */

/* environment.c - Querying and controlling the OpenMP environment */
#include <stdio.h>
#include <omp.h>

int main(void)
{
    printf("Available processors     : %d\n", omp_get_num_procs());
    printf("Default maximum threads  : %d\n", omp_get_max_threads());
    printf("Inside a parallel region : %d\n", omp_in_parallel());

    omp_set_num_threads(3);           /* takes priority over OMP_NUM_THREADS */
    #pragma omp parallel
    {
        #pragma omp single                  /* only one thread prints */
        printf("Team of %d threads (in parallel: %d)\n",
               omp_get_num_threads(), omp_in_parallel());
    }

    #pragma omp parallel num_threads(2)   /* the clause takes priority */
    {
        #pragma omp master
        printf("Region with num_threads: %d threads\n", omp_get_num_threads());
    }
    printf("Clock resolution: %.1e s\n", omp_get_wtick());
    return 0;
}
