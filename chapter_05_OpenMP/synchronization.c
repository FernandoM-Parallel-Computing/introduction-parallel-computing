/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.4.2. Synchronisation directives
   Listing 5.8 (repository: introduction-parallel-computing) */

/* synchronization.c - Cost of critical, atomic and reduction */
#include <stdio.h>
#include <omp.h>
#define N 20000000

int main(void)
{
    double t0;
    long c1 = 0, c2 = 0, c3 = 0;

    t0 = omp_get_wtime();
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        #pragma omp critical          /* general mutual exclusion */
        c1++;
    }
    printf("critical : %ld in %.3f s\n", c1, omp_get_wtime() - t0);

    t0 = omp_get_wtime();
    #pragma omp parallel for
    for (int i = 0; i < N; i++) {
        #pragma omp atomic            /* atomic update in hardware */
        c2++;
    }
    printf("atomic   : %ld in %.3f s\n", c2, omp_get_wtime() - t0);

    t0 = omp_get_wtime();
    #pragma omp parallel for reduction(+:c3)   /* private copies */
    for (int i = 0; i < N; i++)
        c3++;
    printf("reduction: %ld in %.3f s\n", c3, omp_get_wtime() - t0);
    return 0;
}
