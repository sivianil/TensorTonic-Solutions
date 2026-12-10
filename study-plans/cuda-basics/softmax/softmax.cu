#include <cuda_runtime.h>
#include<math.h>

__global__ void softmax_kernel(const float* input, float* output, int N) {
    // Write the float32 results into output; this kernel returns no value.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float lse = 0.0f;
    float prev_max = -INFINITY;
    // Find the maximum of the input vector and sum of its exponentials in a single reduction pass
    for (int i = 0; i < N; i++) {
        float new_max = fmaxf(prev_max, input[i]);
        // it cancels out the previous max and substract with new_max for every element
        lse = lse * expf(prev_max - new_max) + expf(input[i] - new_max);
        prev_max = new_max;
    }
    __syncthreads();

    if (idx < N) {
        output[idx] = expf(input[idx] - prev_max) / lse;
    }
    __syncthreads();
    
}

extern "C" void solve(const float* input, float* output, int N) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    softmax_kernel<<<blocks, threads>>>(input, output, N);
    cudaDeviceSynchronize();
}