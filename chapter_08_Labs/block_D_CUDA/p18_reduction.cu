/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.5.3. Lab 18: Parallel reduction, from atomics to shared
     memory
   Listing 8.18 (repository: introduction-parallel-computing) */

/* p18_reduction.cu - Lab 18: three versions of the sum of a vector of
   integers on the GPU, from the most naive to the most efficient */
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef N
#define N (1 << 24)
#endif
#define THREADS 256

/* V1: each thread adds its element to the total with an atomic operation */
__global__ void v1_atomic(const int *x, int *total, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(total, x[i]);
}

/* V2: tree in shared memory and one atomic per block */
__global__ void v2_shared(const int *x, int *total, int n)
{
    __shared__ int s[THREADS];
    int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    s[t] = (i < n) ? x[i] : 0;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step) s[t] += s[t + step];
        __syncthreads();
    }
    if (t == 0) atomicAdd(total, s[0]);
}

/* V3: like V2, but first each thread accumulates many elements, walking
   the vector with a stride equal to the total number of threads
   (grid-stride) */
__global__ void v3_accumulate(const int *x, int *total, int n)
{
    __shared__ int s[THREADS];
    int t = threadIdx.x, sum = 0;
    int stride = blockDim.x * gridDim.x;         /* threads in the whole grid */
    for (int i = blockIdx.x * blockDim.x + t; i < n; i += stride)
        sum += x[i];
    s[t] = sum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step) s[t] += s[t + step];
        __syncthreads();
    }
    if (t == 0) atomicAdd(total, s[0]);
}

int main(void)
{
    int *x = (int *)malloc(N * sizeof(int));
    long long expected = 0;
    for (int i = 0; i < N; i++) { x[i] = i % 10; expected += x[i]; }
    int *dx, *dtotal, total;
    CHECK(cudaMalloc(&dx, N * sizeof(int)));
    CHECK(cudaMalloc(&dtotal, sizeof(int)));
    CHECK(cudaMemcpy(dx, x, N * sizeof(int), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    const char *name[3] = {"V1 global atomic", "V2 shared",
                           "V3 accumulate + shared"};
    int blocks = (N + THREADS - 1) / THREADS;
    for (int v = 0; v < 3; v++) {
        CHECK(cudaMemset(dtotal, 0, sizeof(int)));
        cudaEventRecord(e0);
        if (v == 0) v1_atomic<<<blocks, THREADS>>>(dx, dtotal, N);
        if (v == 1) v2_shared<<<blocks, THREADS>>>(dx, dtotal, N);
        if (v == 2) v3_accumulate<<<160, THREADS>>>(dx, dtotal, N); /* 4*40 */
        cudaEventRecord(e1);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(&total, dtotal, sizeof(int), cudaMemcpyDeviceToHost));
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        printf("%-24s sum = %d (%s)  %8.3f ms  %6.1f GB/s\n", name[v],
               total, total == expected ? "ok" : "ERROR", ms,
               N * 4.0 / (ms * 1e6));
    }
    cudaFree(dx); cudaFree(dtotal); free(x);
    return 0;
}
