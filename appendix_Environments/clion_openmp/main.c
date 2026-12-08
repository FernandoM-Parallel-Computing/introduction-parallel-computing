#include <omp.h>
#include <stdio.h>

int main(void) {
    // Use 4 threads for the parallel region
    omp_set_num_threads(4);

    // Start the parallel block with OpenMP
#pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        int total_threads = omp_get_num_threads();

        printf("Hello world from thread %d of %d\n", thread_id, total_threads);
    }

    return 0;
}
