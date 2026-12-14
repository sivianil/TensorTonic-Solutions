#include <cuda_runtime.h>
#include <math.h>

__global__ void layer_norm_kernel(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    
    __shared__ float smem[256];
    // Write code here
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (bid < M) {

        // Initialize Row pointers of input and output
        const float* in_row = input + bid * N;
        float* out_row = output + bid * N;
        
        float lmean = 0.0f;
        float lvar = 0.0f;
        
        for (int i = tid; i < N; i += blockDim.x) {
            // Load from global mem into register
            float val = in_row[i];
    
            lmean += val;
        }    
        // Write the sum of the values loaded by each thread Id
        smem[tid] = lmean;
        __syncthreads();
        
        // Now we have local sums, it's time for reductions 
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem[tid] += smem[tid + stride];
            }
            __syncthreads();
        }
    
        float gmean = smem[0] / N;
        __syncthreads();

        for (int i = tid; i < N; i += blockDim.x) {
            // Load from global mem into register
            float val = in_row[i];
    
            lvar += (val - gmean) * (val - gmean);
        }   
        smem[tid] = lvar;
        __syncthreads();
    
        // global variance using reduction
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem[tid] += smem[tid + stride];
            }
            __syncthreads();
        }
    
        float gvar = smem[0] / N;
        float inv_stdev = rsqrtf(gvar + eps);
        __syncthreads();
        
        // Normalize and store output
        for (int i = tid; i < N; i += blockDim.x) {
            out_row[i] = (in_row[i] - gmean) * inv_stdev * gamma[i] + beta[i];
        }
    }
}

extern "C" void solve(const float* input, const float* gamma, const float* beta, float* output, int M, int N, float eps) {
    int threads = 256;
    dim3 blocks(M);
    layer_norm_kernel<<<blocks, threads>>>(input, gamma, beta, output, M, N, eps);
    cudaDeviceSynchronize();
}
