/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.1.3. Directives, clauses and compilation
   Listing 5.1 (repository: introduction-parallel-computing) */

/* hello_omp.c - First parallel region with OpenMP */
#include <stdio.h>
#include <omp.h>

int main(void)
{
    printf("Master thread: before the parallel region\n");

    #pragma omp parallel              /* fork: a team of threads is created */
    {
        int id = omp_get_thread_num();      /* thread identifier */
        int nt = omp_get_num_threads();     /* threads in the team */
        printf("Hello from thread %d of %d\n", id, nt);
    }                                 /* join: implicit barrier */

    printf("Master thread: after the parallel region\n");
    return 0;
}
