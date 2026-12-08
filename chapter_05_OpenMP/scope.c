/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.2.1. Shared and private variables
   Listing 5.3 (repository: introduction-parallel-computing) */

/* scope.c - Effect of the shared, private and firstprivate clauses */
#include <stdio.h>
#include <omp.h>

int main(void)
{
    int a = 10, b = 20, c = 30;
    omp_set_num_threads(4);

    #pragma omp parallel shared(a) private(b) firstprivate(c)
    {
        int id = omp_get_thread_num();   /* declared inside: private */
        b = id;          /* private: uninitialised copy, assigned here */
        c = c + id;      /* firstprivate: copy initialised to 30 */
        if (id == 0) a = 99;  /* shared: a single variable for everyone */
        #pragma omp barrier
        printf("Thread %d: a = %d, b = %d, c = %d\n", id, a, b, c);
    }
    /* After the region: a keeps the change; b and c, their original value */
    printf("Outside: a = %d, b = %d, c = %d\n", a, b, c);
    return 0;
}
