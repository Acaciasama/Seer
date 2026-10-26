#pragma once

#include <cuda.h>
#include <cub/cub.cuh>
#include "cuda_fp16.h"
#include "core/Scalar.cuh"
#include "core/Vector.cuh"
#include "core/Reduction.cuh"
#include "core/DeviceOps.cuh"

namespace cs  = core::Scalar;
namespace csc = core::Scalar::CuScalar;

// grid  (bs, nh, Nls)
// block (d, 1, 1) 

// template 
// <
//     typename cuscalar_t,
//     int Nls,
//     int d
// >
// __global__ void compute_cent_kernel
// (
//     const cuscalar_t * __restrict__ query_states, // shaped (bs, nh, q_len, d)
//     const cuscalar_t * __restrict__ l1_cents,    // shaped (nh_k, nlist, d)
//     cuscalar_t * __restrict__ d_l1_cent, // shaped (bs, nh, q_len, nlist)
//     const bool * __restrict__ mask_empty, // shaped (bs, nh, q_len, nlist)
//     const int bs,
//     const int nh,
//     const int nh_k
// )
// {
//     // grid sized (bs, nh, nlist)
//     // block sized (d, 1, 1)
//     using v16_t = typename core::Vector::VectorType<16>::type; // 16 bytes

//     const int b = blockIdx.x;
//     const int h = blockIdx.y;
//     const int sid = blockIdx.z;
// 	const int tid = threadIdx.x;

//     // GQA example: nh=32, nh_k=8, query with h=(0,1,2,3),(4,5,6,7) will attend to key_codes with hk=0,1
// 	const int hk = h / (nh / nh_k);

//     // prepare min value
//     const cuscalar_t fill_value = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
//     // mask
//     if(mask_empty[b*nh*Nls + h*Nls + sid] == true) {
//         d_l1_cent[b*nh*Nls + h*Nls + sid] = fill_value;
//         return;
//     }

//     // use query and key_cent calculate ad_lut
//     // the last dim of query will load as (M, d//M)
//     // __shared__ cuscalar_t local_query[d]; // regarded as [M, d//M]
//     // __shared__ cuscalar_t local_cents[d];
//     __shared__ cuscalar_t local_d1[d];

//     // calculate local d1 each thread
//     local_d1[tid] = csc::mul<cuscalar_t>()(
//         query_states[b*nh*d + h*d + tid], 
//         l1_cents[hk*Nls*d + sid*d + tid]
//     );
//     __syncthreads();

//     // reduce
//     for (int s = blockDim.x / 2; s > 0; s >>= 1) {
//         if (tid < s) {
//             local_d1[tid] = csc::add<cuscalar_t>()(local_d1[tid], local_d1[tid + s]);
//         }
//         __syncthreads();
//     }
    
//     d_l1_cent[b*nh*Nls + h*Nls + sid] = local_d1[0];
// }

template 
<
    typename cuscalar_t,
    int Nls,
    int d
>
__global__ void compute_cent_kernel_warp
(
    const cuscalar_t * __restrict__ query_states, // shaped (bs, nh, q_len, d)
    const cuscalar_t * __restrict__ l1_cents,    // shaped (nh_k, nlist, d)
    cuscalar_t * __restrict__ d_l1_cent, // shaped (bs, nh, q_len, nlist)
    const bool * __restrict__ mask_empty, // shaped (bs, nh_k, nlist)
    const int bs,
    const int nh,
    const int nh_k
)
{
    // Each warp computes one centroid score.
    // A warp contains 32 threads.
    constexpr int WARP_SIZE = 32;
    constexpr int ELEMENTS_PER_THREAD = (d + WARP_SIZE - 1) / WARP_SIZE;
    
    // Compute indices within the warp.
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    
    // Compute the global indices.
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int sid_base = blockIdx.z * blockDim.x / WARP_SIZE + warp_id;
    
    // Guard against out-of-range centroids.
    if (sid_base >= Nls) return;
    
    // Map query heads to KV heads for GQA.
    const int hk = h / (nh / nh_k);
    
    // Prepare the masked fill value.
    const cuscalar_t fill_value = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
    
    // Skip empty clusters.
    if (mask_empty[b*nh*Nls + hk*Nls + sid_base] == true) {
        if (lane_id == 0) {
            d_l1_cent[b*nh*Nls + h*Nls + sid_base] = fill_value;
        }
        return;
    }
    
    // Compute base offsets.
    const int query_base = b * nh * d + h * d;
    const int cent_base = hk * Nls * d + sid_base * d;
    
    // Each thread accumulates multiple element products.
    cuscalar_t thread_sum = cs::to_cuscalar<cuscalar_t>(0.0f);
    
    // Multiply and accumulate the elements assigned to this thread.
    #pragma unroll
    for (int i = 0; i < ELEMENTS_PER_THREAD; i++) {
        const int idx = lane_id + i * WARP_SIZE;
        if (idx < d) {
            cuscalar_t query_val = query_states[query_base + idx];
            cuscalar_t cent_val = l1_cents[cent_base + idx];
            thread_sum = csc::add<cuscalar_t>()(
                thread_sum,
                csc::mul<cuscalar_t>()(query_val, cent_val)
            );
        }
    }
    
    // Reduce within the warp using shuffle instructions.
    // This avoids shared memory and block-wide synchronization.
    #pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2) {
        // Reduce with warp shuffle-down operations.
        cuscalar_t other = __shfl_down_sync(0xffffffff, thread_sum, offset);
        if (lane_id < offset) {
            thread_sum = csc::add<cuscalar_t>()(thread_sum, other);
        }
    }
    
    // Only lane zero writes the result.
    if (lane_id == 0) {
        d_l1_cent[b*nh*Nls + h*Nls + sid_base] = thread_sum;
    }
}

// ****************************************** //

template 
<
typename cuscalar_t, 
int Nls, 
int WARP_SIZE = 32,
int WARPS_PER_BLOCK = 4,
int THREADS_PER_BLOCK = 128,
int NUM_ELEMENTS = 4
>
__global__ void uint16_topk_kernel(
    const cuscalar_t* __restrict__ d_l1_cent,
    uint16_t* __restrict__ l1_cent_range,
    const int bs, 
    const int nh, 
    const int nprobe)
{
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int tid = threadIdx.x;

    const cuscalar_t* input_data = d_l1_cent + batch_idx * nh * Nls + head_idx * Nls;
    
    cuscalar_t thread_keys[NUM_ELEMENTS];
    uint16_t thread_values[NUM_ELEMENTS];
    
    for (int i = tid; i < Nls; i += blockDim.x) {
        int a = i / blockDim.x;
        thread_keys[a] = input_data[i];
        thread_values[a] = i;
    }
    
    __syncthreads();

    // Define the block radix-sort specialization.
    using BlockRadixSort = cub::BlockRadixSort<cuscalar_t, THREADS_PER_BLOCK, NUM_ELEMENTS, uint16_t>;
    
    // Allocate temporary storage in shared memory.
    __shared__ typename BlockRadixSort::TempStorage temp_storage;
    
    // Sort each block in descending order.
    BlockRadixSort(temp_storage).SortDescending(thread_keys, thread_values);
    
    // Ensure sorting is complete.
    __syncthreads();
    
    // Write the first nprobe sorted indices.
    if (tid*NUM_ELEMENTS < nprobe) {
        int out_idx = batch_idx * nh * nprobe + head_idx * nprobe + tid*NUM_ELEMENTS;
        for(int i = 0; i < NUM_ELEMENTS; ++i) {
            l1_cent_range[out_idx + i] = thread_values[i];
        }
    }

}


