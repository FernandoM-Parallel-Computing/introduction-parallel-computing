/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 7. GPU Programming with CUDA
   Section: 7.4.3. Unified memory
   Listing 7.5 (repository: introduction-parallel-computing) */

/* saxpy_unified.cu - SAXPY (y = a*x + y) with unified memory:
   a single pointer valid on the CPU and on the GPU, without cudaMemcpy */
#include <cstdio>
#include <cmath>

#ifndef N
#define N (1 << 24)
#endif

__global__ void saxpy(int n, float a, const float *x, float *y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
}

int main(void)
{
    float *x, *y;
    cudaMallocManaged(&x, N * sizeof(float));   /* unified memory */
    cudaMallocManaged(&y, N * sizeof(float));
    for (int i = 0; i < N; i++) { x[i] = 1.0f; y[i] = 2.0f; }  /* on the CPU */

    int threads = 256, blocks = (N + threads - 1) / threads;
    saxpy<<<blocks, threads>>>(N, 3.0f, x, y);             /* on the GPU */
    cudaError_t err = cudaDeviceSynchronize();   /* essential */
    if (err != cudaSuccess) {
        printf("CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    float max_err = 0.0f;                         /* back on the CPU */
    for (int i = 0; i < N; i++) max_err = fmaxf(max_err, fabsf(y[i] - 5.0f));
    printf("y[0] = %.1f, maximum error = %.1e\n", y[0], max_err);
    cudaFree(x); cudaFree(y);
    return 0;
}
