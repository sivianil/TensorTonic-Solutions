#include <cuda_runtime.h>
#include <math.h>

__global__ void rms_norm_kernel(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    // Write code here
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < M) {
        double sum_sq = 0.0f;
        for (int j=0;j<N;j++) {
            double val = input[id*N+j];
            sum_sq += val * val;
        }
        float rms = sqrt((sum_sq/N)+eps);
        for (int j=0;j<N;j++) {
            output[id*N+j] = (input[id*N+j] / rms) * gamma[j];
        }
    }
}

extern "C" void solve(const float* input, const float* gamma, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    rms_norm_kernel<<<blocks, threads>>>(input, gamma, output, M, N, eps);
    cudaDeviceSynchronize();
}