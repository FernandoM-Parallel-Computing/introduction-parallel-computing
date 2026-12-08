/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 7. GPU Programming with CUDA
   Section: 7.6.1. Parallel reduction with shared memory
   Listing 7.6 (repository: introduction-parallel-computing) */

/* reduction.cu - Sum of a vector on the GPU with shared memory:
   each block reduces its data as a tree and the CPU adds the partial sums */
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef N
#define N (1 << 24)
#endif
#define THREADS 256                 /* power of 2 */

__global__ void reduce(const float *x, float *partial, int n)
{
    __shared__ float s[THREADS];    /* shared by the block */
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? x[i] : 0.0f;   /* each thread loads one item */
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step)               /* the active half adds the other half */
            s[t] += s[t + step];
        __syncthreads();            /* everyone waits before the next step */
    }
    if (t == 0)                     /* thread 0 writes the partial sum */
        partial[blockIdx.x] = s[0];
}

int main(void)
{
    int blocks = (N + THREADS - 1) / THREADS;
    float *x = (float *)malloc(N * sizeof(float));
    float *partial = (float *)malloc(blocks * sizeof(float));
    for (int i = 0; i < N; i++) x[i] = (float)(i % 10);   /* exact sum */

    float *d_x, *d_partial;
    CHECK(cudaMalloc(&d_x, N * sizeof(float)));
    CHECK(cudaMalloc(&d_partial, blocks * sizeof(float)));
    CHECK(cudaMemcpy(d_x, x, N * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    reduce<<<blocks, THREADS>>>(d_x, d_partial, N);
    cudaEventRecord(e1);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(partial, d_partial, blocks * sizeof(float),
                     cudaMemcpyDeviceToHost));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);

    double gpu = 0.0, cpu = 0.0;
    for (int b = 0; b < blocks; b++) gpu += partial[b];   /* final step */
    for (int i = 0; i < N; i++) cpu += x[i];
    printf("GPU sum = %.0f  CPU sum = %.0f  (%d partial sums)\n",
           gpu, cpu, blocks);
    printf("Kernel: %.3f ms, %.1f GB/s\n", ms, N * 4.0 / (ms * 1e6));
    cudaFree(d_x); cudaFree(d_partial); free(x); free(partial);
    return 0;
}
