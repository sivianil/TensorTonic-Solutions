#include <cuda_runtime.h>
#include <float.h>

__global__ void min_block_kernel(const float* input, float* block_mins, int N) {
    // A block contain 256 threads, each threads process on (blocks) elements
    __shared__ float smem[256];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    // Load the block elements onto shared mem
    float val = FLT_MAX;
    if (gid < N) {
        val = input[gid];
    }
    smem[tid] = val;
    __syncthreads();
    
    // Compute the partial minima within a block; Reduce 256 values to single maxima
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        // compute the manimum of element located at tid and tid + stride
        if (tid < stride) {
            smem[tid] = fminf(smem[tid], smem[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_mins[blockIdx.x] = smem[0];
    }
    
}

__global__ void min_reduce_kernel(const float* __restrict__ block_mins, float* __restrict__ global_min, int num_blocks) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    // 1. Grid-stride / per-thread min over block_mins
    float thread_min = INFINITY;
    for (int i = tid; i < num_blocks; i += stride) {
        thread_min = fminf(thread_min, block_mins[i]);
    }

    // 2. Warp-level reduction using shuffle XOR
    unsigned int mask = 0xffffffffu;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(mask, thread_min, offset);
        thread_min = fminf(thread_min, other);
  }

  // 3. Block-level reduction via shared memory across warps
    __shared__ float warp_mins[32];  // supports up to 1024 threads/block (32 warps)
    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;
    int num_warps = (blockDim.x + warpSize - 1) / warpSize;

    if (lane == 0) {
        warp_mins[warp_id] = thread_min;
    }
    __syncthreads();
    
    if (warp_id == 0) {
        float block_min = (lane < num_warps) ? warp_mins[lane] : FLT_MAX;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(mask, block_min, offset);
        block_min = fminf(block_min, other);
    }

    // 4. Write final block maximum (use atomicMax if gridDim.x > 1)
    if (lane == 0) {
        *global_min = block_min;
    }
  }
}

extern "C" void solve(const float* input, float* result, int N) {
    int threads = 256;
    int blocks1 = (N + threads - 1) / threads;

    float* d_block_mins = nullptr;
    cudaMalloc(&d_block_mins, blocks1 * sizeof(float));

    min_block_kernel<<<blocks1, threads>>>(input, d_block_mins, N);
    min_reduce_kernel<<<1, threads>>>(d_block_mins, result, blocks1);

    cudaDeviceSynchronize();
    cudaFree(d_block_mins);
}
