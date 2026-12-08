/* Book: Introduction to Parallel Computing (F. J. Moutinho, 2026)
   Chapter 8. Parallel Computing Labs
   Section: 8.5.5. Lab 20: The Mandelbrot set on the GPU
   Listing 8.20 (repository: introduction-parallel-computing) */

/* p20_mandelbrot.cu - Lab 20: the Mandelbrot set on the GPU with
   one thread per pixel; compares float, double and the CPU version */
#include <cstdio>
#include <cstdlib>
#include <ctime>

#define CHECK(call) do { cudaError_t e_ = (call);                        \
    if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error '%s' at %s:%d\n", \
        cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

#ifndef W
#define W 1200                       /* same parameters as Lab 9 */
#endif
#ifndef H
#define H 800
#endif
#define MAXIT 2000

template <typename T>                /* the same kernel in float and double */
__global__ void mandel(unsigned char *img)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    T cr = (T)-2.2 + (T)3.2 * x / W, ci = (T)-0.4 + (T)1.6 * y / H;
    T zr = 0, zi = 0;
    int k = 0;
    while (k < MAXIT && zr * zr + zi * zi < (T)4) {
        T t = zr * zr - zi * zi + cr;
        zi = (T)2 * zr * zi + ci;
        zr = t;
        k++;
    }
    img[y * W + x] = (k == MAXIT) ? 0 : (unsigned char)(255 - (k * 8) % 256);
}

static void mandel_cpu(unsigned char *img)       /* sequential reference */
{
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            double cr = -2.2 + 3.2 * x / W, ci = -0.4 + 1.6 * y / H;
            double zr = 0.0, zi = 0.0;
            int k = 0;
            while (k < MAXIT && zr * zr + zi * zi < 4.0) {
                double t = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = t;
                k++;
            }
            img[y * W + x] = (k == MAXIT) ? 0
                           : (unsigned char)(255 - (k * 8) % 256);
        }
}

int main(void)
{
    unsigned char *cpu = (unsigned char *)malloc(W * H);
    unsigned char *gpu_f = (unsigned char *)malloc(W * H);
    unsigned char *gpu_d = (unsigned char *)malloc(W * H);
    unsigned char *dimg;
    CHECK(cudaMalloc(&dimg, W * H));
    dim3 threads(16, 16), blocks((W + 15) / 16, (H + 15) / 16);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    float ms_f, ms_d;

    mandel<float><<<blocks, threads>>>(dimg);          /* warm-up */
    cudaEventRecord(e0);
    mandel<float><<<blocks, threads>>>(dimg);
    cudaEventRecord(e1);
    CHECK(cudaGetLastError()); CHECK(cudaEventSynchronize(e1));
    cudaEventElapsedTime(&ms_f, e0, e1);
    CHECK(cudaMemcpy(gpu_f, dimg, W * H, cudaMemcpyDeviceToHost));

    cudaEventRecord(e0);
    mandel<double><<<blocks, threads>>>(dimg);
    cudaEventRecord(e1);
    CHECK(cudaGetLastError()); CHECK(cudaEventSynchronize(e1));
    cudaEventElapsedTime(&ms_d, e0, e1);
    CHECK(cudaMemcpy(gpu_d, dimg, W * H, cudaMemcpyDeviceToHost));

    clock_t c0 = clock();
    mandel_cpu(cpu);
    double ms_cpu = 1000.0 * (clock() - c0) / CLOCKS_PER_SEC;

    int diff_f = 0, diff_d = 0;
    for (int i = 0; i < W * H; i++) {
        diff_f += gpu_f[i] != cpu[i];
        diff_d += gpu_d[i] != cpu[i];
    }
    printf("CPU (1 core, double): %9.1f ms\n", ms_cpu);
    printf("GPU float:  %9.2f ms  speedup %6.0fx  differing pixels %d\n",
           ms_f, ms_cpu / ms_f, diff_f);
    printf("GPU double: %9.2f ms  speedup %6.0fx  differing pixels %d\n",
           ms_d, ms_cpu / ms_d, diff_d);
    FILE *f = fopen("mandelbrot_gpu.pgm", "wb");
    fprintf(f, "P5\n%d %d\n255\n", W, H);
    fwrite(gpu_d, 1, W * H, f);
    fclose(f);
    printf("Image saved to mandelbrot_gpu.pgm\n");
    cudaFree(dimg); free(cpu); free(gpu_f); free(gpu_d);
    return 0;
}
