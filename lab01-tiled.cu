#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

#define CHECK(x) do { \
  cudaError_t e = (x); \
  if (e != cudaSuccess) { \
    fprintf(stderr, "%s\n", cudaGetErrorString(e)); \
    exit(1); \
  } \
} while (0)

__global__ void matmul(const float *A, const float *B,
                       float *C, int n) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * 16 + y;
    int col = blockIdx.x * 16 + x;
    float sum = 0;

    for (int t = 0; t < (n+15)/16; t++) {
        int aCol = t*16 + x;
        int bRow = t*16 + y;
        As[y][x] = (row<n && aCol<n) ? A[row*n+aCol] : 0;
        Bs[y][x] = (bRow<n && col<n) ? B[bRow*n+col] : 0;
        __syncthreads();

        for (int k = 0; k < 16; k++)
            sum += As[y][k] * Bs[k][x];
        __syncthreads();
    }
    if (row<n && col<n) C[row*n+col] = sum;
}

int main() {
    const int N = 512;
    const size_t bytes = N*N*sizeof(float);
    std::vector<float> A(N*N), B(N*N), C(N*N, 0), G(N*N);
    for (int i = 0; i < N*N; i++) {
        A[i] = i % 7;
        B[i] = i % 11;
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < N; r++)
        for (int k = 0; k < N; k++)
            for (int c = 0; c < N; c++)
                C[r*N+c] += A[r*N+k] * B[k*N+c];
    auto t1 = std::chrono::steady_clock::now();
    double cpu = std::chrono::duration<double, std::milli>(t1-t0).count();

    float *dA, *dB, *dC;
    CHECK(cudaMalloc(&dA, bytes));
    CHECK(cudaMalloc(&dB, bytes));
    CHECK(cudaMalloc(&dC, bytes));
    CHECK(cudaMemcpy(dA, A.data(), bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(dB, B.data(), bytes, cudaMemcpyHostToDevice));
    dim3 threads(16, 16), blocks((N+15)/16, (N+15)/16);

    matmul<<<blocks, threads>>>(dA, dB, dC, N);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    for (int i = 0; i < 10; i++)
        matmul<<<blocks, threads>>>(dA, dB, dC, N);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    float gpu;
    CHECK(cudaEventElapsedTime(&gpu, start, stop));
    gpu /= 10;
    CHECK(cudaMemcpy(G.data(), dC, bytes, cudaMemcpyDeviceToHost));

    if (C != G) { puts("FAIL: Results differ"); return 1; }
    puts("PASS: CPU and GPU results match");
    printf("CPU: %.3f ms\n", cpu);
    printf("GPU: %.3f ms\n", gpu);
    printf("Kernel-only speedup: %.2fx\n", cpu/gpu);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(dA));
    CHECK(cudaFree(dB));
    CHECK(cudaFree(dC));
}

