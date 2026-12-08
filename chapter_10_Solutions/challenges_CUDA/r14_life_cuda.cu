/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 10. Annotated Solutions
   Section: CUDA challenges
   Listing 10.14 (repository: introduction-parallel-computing) */

/* r14_life_cuda.cu - Challenge R14: Game of Life on the GPU, with the same
   initial grid as Challenge R6 so that the result can be compared */
#include <cstdio>
#include <cstdlib>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef N
#define N 1000
#endif
#ifndef GENERATIONS
#define GENERATIONS 200
#endif
#define M (N + 2)                        /* grid with a border of zeros */

__global__ void step(const unsigned char *a, unsigned char *b)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;  /* 1..N */
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > N || j > N) return;
    int v = a[(i-1)*M + j-1] + a[(i-1)*M + j] + a[(i-1)*M + j+1]
          + a[i*M + j-1]                      + a[i*M + j+1]
          + a[(i+1)*M + j-1] + a[(i+1)*M + j] + a[(i+1)*M + j+1];
    b[i*M + j] = (v == 3) || (a[i*M + j] && v == 2);
}

int main(void)
{
    size_t bytes = (size_t)M * M;
    unsigned char *a = (unsigned char *)calloc(bytes, 1);
    unsigned s = 7u;                     /* same sequence as Challenge R6 */
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= N; j++) {
            s = 1664525u * s + 1013904223u;
            a[i * M + j] = (s >> 28) < 4;
        }
    unsigned char *da, *db;
    CHECK(cudaMalloc(&da, bytes)); CHECK(cudaMalloc(&db, bytes));
    CHECK(cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(db, a, bytes, cudaMemcpyHostToDevice));  /* borders */
    dim3 threads(32, 8), blocks((N + 31) / 32, (N + 7) / 8);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int g = 0; g < GENERATIONS; g++) {
        step<<<blocks, threads>>>(da, db);
        unsigned char *t = da; da = db; db = t;  /* swap the pointers */
    }
    cudaEventRecord(e1);
    CHECK(cudaGetLastError()); CHECK(cudaEventSynchronize(e1));
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    CHECK(cudaMemcpy(a, da, bytes, cudaMemcpyDeviceToHost));
    long alive = 0;
    for (size_t k = 0; k < bytes; k++) alive += a[k];
    printf("%d generations in %.2f ms, %ld live cells\n",
           GENERATIONS, ms, alive);
    cudaFree(da); cudaFree(db); free(a);
    return 0;
}
