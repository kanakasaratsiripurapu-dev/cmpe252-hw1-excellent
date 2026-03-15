// benchmark_cublas.cu
// cuBLAS GEMM benchmark: cublasSgemm (FP32) vs cublasGemmEx (TF32 tensor cores)
// Kanaka Sarat Siripurapu, 019132776, CMPE 252
//
// compile: nvcc -O3 -lcublas benchmark_cublas.cu -o benchmark_cublas
// run:     ./benchmark_cublas

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <vector>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if(err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
}

#define CHECK_CUBLAS(call) { \
    cublasStatus_t st = call; \
    if(st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d code=%d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
}

// fills array with random floats between 0 and 1
void fill_random(float* arr, int n) {
    for(int i = 0; i < n; i++)
        arr[i] = (float)rand() / RAND_MAX;
}

struct GemmResult {
    int M, N, K;
    float fp32_ms, tf32_ms;
    double fp32_tflops, tf32_tflops;
    float speedup;
};

GemmResult run_gemm_bench(cublasHandle_t handle, int M, int N, int K,
                          int warmup = 50, int iters = 200) {
    size_t sizeA = (size_t)M * K;
    size_t sizeB = (size_t)K * N;
    size_t sizeC = (size_t)M * N;

    // allocate host memory and fill with random data
    float* hA = new float[sizeA];
    float* hB = new float[sizeB];
    fill_random(hA, sizeA);
    fill_random(hB, sizeB);

    // allocate device memory
    float *dA, *dB, *dC;
    CHECK_CUDA(cudaMalloc(&dA, sizeA * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dB, sizeB * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dC, sizeC * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(dA, hA, sizeA * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB, sizeB * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(dC, 0, sizeC * sizeof(float)));

    delete[] hA;
    delete[] hB;

    float alpha = 1.0f, beta = 0.0f;

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    GemmResult res;
    res.M = M; res.N = N; res.K = K;
    double flops = 2.0 * M * N * K;  // multiply-add = 2 ops

    // ============ FP32 baseline (cublasSgemm, no tensor cores) ============
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    // warmup
    for(int i = 0; i < warmup; i++) {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    M, N, K, &alpha, dA, M, dB, K, &beta, dC, M);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // timed runs
    CHECK_CUDA(cudaEventRecord(start));
    for(int i = 0; i < iters; i++) {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                    M, N, K, &alpha, dA, M, dB, K, &beta, dC, M);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms_total;
    CHECK_CUDA(cudaEventElapsedTime(&ms_total, start, stop));
    res.fp32_ms = ms_total / iters;
    res.fp32_tflops = (flops / (res.fp32_ms * 1e-3)) / 1e12;

    // ============ TF32 tensor core path (cublasGemmEx) ============
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_TF32_TENSOR_OP_MATH));

    for(int i = 0; i < warmup; i++) {
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                     M, N, K,
                     &alpha,
                     dA, CUDA_R_32F, M,
                     dB, CUDA_R_32F, K,
                     &beta,
                     dC, CUDA_R_32F, M,
                     CUBLAS_COMPUTE_32F_FAST_TF32,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaEventRecord(start));
    for(int i = 0; i < iters; i++) {
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                     M, N, K,
                     &alpha,
                     dA, CUDA_R_32F, M,
                     dB, CUDA_R_32F, K,
                     &beta,
                     dC, CUDA_R_32F, M,
                     CUBLAS_COMPUTE_32F_FAST_TF32,
                     CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    CHECK_CUDA(cudaEventElapsedTime(&ms_total, start, stop));
    res.tf32_ms = ms_total / iters;
    res.tf32_tflops = (flops / (res.tf32_ms * 1e-3)) / 1e12;

    res.speedup = res.fp32_ms / res.tf32_ms;

    // cleanup
    CHECK_CUDA(cudaFree(dA));
    CHECK_CUDA(cudaFree(dB));
    CHECK_CUDA(cudaFree(dC));
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return res;
}

int main() {
    // print gpu info
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("Compute: SM %d.%d, SMs: %d\n\n", prop.major, prop.minor, prop.multiProcessorCount);

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // matrix sizes to benchmark
    int sizes[][3] = {
        {256,  256,  256},
        {512,  512,  512},
        {1024, 1024, 1024},
        {2048, 2048, 2048},
        {4096, 4096, 4096},
        {8192, 8192, 8192},
        {1024, 4096, 1024},
        {4096, 1024, 4096},
        {2048, 4096, 2048},
        {4096, 4096, 1024},
    };
    int num_sizes = sizeof(sizes) / sizeof(sizes[0]);

    // open csv for writing
    FILE* csv = fopen("cublas_results.csv", "w");
    fprintf(csv, "M,N,K,fp32_ms,tf32_ms,fp32_tflops,tf32_tflops,speedup\n");

    printf("%-8s %-8s %-8s | %-10s %-10s | %-9s %-9s | %s\n",
           "M", "N", "K", "FP32(ms)", "TF32(ms)", "FP32 TF/s", "TF32 TF/s", "Speedup");
    printf("------------------------------------------------------------------------\n");

    for(int i = 0; i < num_sizes; i++) {
        int M = sizes[i][0], N = sizes[i][1], K = sizes[i][2];
        GemmResult r = run_gemm_bench(handle, M, N, K);

        printf("%-8d %-8d %-8d | %-10.4f %-10.4f | %-9.3f %-9.3f | %.2fx\n",
               r.M, r.N, r.K, r.fp32_ms, r.tf32_ms,
               r.fp32_tflops, r.tf32_tflops, r.speedup);

        fprintf(csv, "%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.4f\n",
                r.M, r.N, r.K, r.fp32_ms, r.tf32_ms,
                r.fp32_tflops, r.tf32_tflops, r.speedup);
    }

    fclose(csv);
    printf("\nResults written to cublas_results.csv\n");

    CHECK_CUBLAS(cublasDestroy(handle));
    return 0;
}
