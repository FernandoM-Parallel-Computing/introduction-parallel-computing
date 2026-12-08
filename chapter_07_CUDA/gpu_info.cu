/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 7. GPU Programming with CUDA
   Section: 7.3.4. Querying the GPU's characteristics
   Listing 7.3 (repository: introduction-parallel-computing) */

/* gpu_info.cu - Querying the characteristics of the available GPU */
#include <cstdio>

int main(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        printf("No CUDA-capable GPU was found\n");
        return 1;
    }
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    printf("GPU 0: %s\n", p.name);
    printf("  Compute capability:              %d.%d\n",
           p.major, p.minor);
    printf("  Multiprocessors (SM):            %d\n", p.multiProcessorCount);
    printf("  Global memory:                   %.1f GB\n",
           p.totalGlobalMem / 1e9);
    printf("  Shared memory per block:         %zu KB\n",
           p.sharedMemPerBlock / 1024);
    printf("  Maximum threads per block:       %d\n", p.maxThreadsPerBlock);
    printf("  Warp size:                       %d threads\n", p.warpSize);
    return 0;
}
