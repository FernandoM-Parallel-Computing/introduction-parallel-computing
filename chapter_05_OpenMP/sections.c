/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 5. Shared-Memory Programming: OpenMP
   Section: 5.3.2. The sections construct
   Listing 5.6 (repository: introduction-parallel-computing) */

/* sections.c - Task parallelism with sections */
#include <stdio.h>
#include <math.h>
#include <omp.h>
#define N 5000000

static double v[N];

int main(void)
{
    double sum = 0.0, maximum = -1e300, norm = 0.0;
    for (int i = 0; i < N; i++) v[i] = sin(0.001 * i);

    #pragma omp parallel sections
    {
        #pragma omp section
        { for (int i = 0; i < N; i++) sum += v[i];
          printf("Sum computed by thread %d\n", omp_get_thread_num()); }
        #pragma omp section
        { for (int i = 0; i < N; i++) if (v[i] > maximum) maximum = v[i];
          printf("Maximum computed by thread %d\n", omp_get_thread_num()); }
        #pragma omp section
        { for (int i = 0; i < N; i++) norm += v[i] * v[i];
          printf("Norm computed by thread %d\n", omp_get_thread_num()); }
    }
    printf("sum = %.4f, maximum = %.4f, norm = %.4f\n",
           sum, maximum, sqrt(norm));
    return 0;
}
