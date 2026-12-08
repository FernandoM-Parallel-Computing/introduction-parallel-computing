/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: CUDA challenges
   Listing 10.15 (repository: introduction-parallel-computing) */

/* r15_pi_cuda.cu - Challenge R15: Monte Carlo estimation of pi on the GPU
   with an independent generator per thread and reduction by blocks */
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#define THREADS 256
#ifndef BLOCKS
#define BLOCKS 1024
#endif
#ifndef POINTS
#define POINTS 4096                    /* points per thread */
#endif

__device__ unsigned xorshift(unsigned &s)  /* fast 32-bit generator */
{
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

__global__ void count(unsigned long long *inside)
{
    __shared__ unsigned tally[THREADS];
    int t = threadIdx.x, id = blockIdx.x * blockDim.x + t;
    unsigned s = 2463534242u ^ (id * 2654435761u);  /* a different seed */
    if (s == 0) s = 1;
    unsigned c = 0;
    for (int k = 0; k < POINTS; k++) {
        float x = xorshift(s) * 2.3283064e-10f;   /* / 2^32 -> [0, 1) */
        float y = xorshift(s) * 2.3283064e-10f;
        c += (x * x + y * y < 1.0f);
    }
    tally[t] = c;
    __syncthreads();
    for (int step = THREADS / 2; step > 0; step /= 2) {
        if (t < step)
            tally[t] += tally[t + step];
        __syncthreads();
    }
    if (t == 0)
        atomicAdd(inside, (unsigned long long)tally[0]);
}

int main(void)
{
    unsigned long long *d_inside, inside = 0;
    CHECK(cudaMalloc(&d_inside, sizeof(inside)));
    CHECK(cudaMemset(d_inside, 0, sizeof(inside)));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    count<<<BLOCKS, THREADS>>>(d_inside);
    cudaEventRecord(e1);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(&inside, d_inside, sizeof(inside),
                     cudaMemcpyDeviceToHost));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    double total = (double)BLOCKS * THREADS * POINTS;
    double pi = 4.0 * inside / total;
    printf("%.0f points, pi = %.6f (error %.1e) in %.2f ms\n",
           total, pi, pi - 3.14159265358979, ms);
    printf("%.2f billion points per second\n",
           total / (ms * 1e6));
    cudaFree(d_inside);
    return 0;
}
