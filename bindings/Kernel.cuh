#pragma once

#include <cuda.h>
#include <cuda_fp16.h>
#include "core/Scalar.cuh"
#include "core/Vector.cuh"
#include "core/Reduction.cuh"
#include "core/DeviceOps.cuh"

namespace cs  = core::Scalar;
namespace csc = core::Scalar::CuScalar;

template <
	typename index_t, 
	int Nls
>
__global__ void compute_prefix_sum_kernel(
    const index_t* ivf_len,				// [bs, nh_k, Nls]
    const index_t* select_nprobe,		// [bs, nh, nprobe]
    int* ivf_len_cumsum_output,  	// [bs, nh, nprobe]
    int* ivf_total_len,  	// [bs, nh]
    int nh,
    int nh_k,
    int nprobe
) {
    extern __shared__ index_t shared_mem[];
    index_t* selected_lens = shared_mem;  // Only nprobe shared-memory entries are needed.

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;

    // GQA example: nh=32, nh_k=8, query with h=(0,1,2,3),(4,5,6,7) will attend to key_codes with hk=0,1
    const int hk = h / (nh / nh_k);

    // 1. Load selected cluster lengths into shared memory.
    if (tid < nprobe) {
        const index_t cen = select_nprobe[b * nh * nprobe + h * nprobe + tid];
        selected_lens[tid] = ivf_len[b * nh_k * Nls + hk * Nls + cen];
    }
    __syncthreads();

    // 2. Compute the parallel prefix sum with Hillis-Steele.
    for (int stride = 1; stride < nprobe; stride *= 2) {
        if (tid >= stride) {
            selected_lens[tid] += selected_lens[tid - stride];
        }
        __syncthreads();
    }

    // 3. Write an exclusive prefix sum to global memory.
    if (tid < nprobe) {
        // Output layout: [bs, nh, nprobe].
        const int output_offset = b * nh * nprobe + h * nprobe;
        
        if (tid == 0) {
            ivf_len_cumsum_output[output_offset + 0] = 0;  // The exclusive prefix sum starts at zero.
        } else {
            ivf_len_cumsum_output[output_offset + tid] = selected_lens[tid - 1];
        }
    }
	if (tid == nprobe - 1) {
		ivf_total_len[b * nh + h] = selected_lens[tid];
	}
}

template <
	typename index_t, 
	int Ns, 
	int Nls 
	>
__global__ void mapping_merge(
    const index_t* ivf_start,		// [bs, nh_k, Nls]
    const index_t* ivf_len,		// [bs, nh_k, Nls]
    const index_t* select_nprobe,	// [bs, nh, nprobe]
    const int* ivf_len_cumsum,	// [bs, nh, nprobe]
    index_t* position,          //[bs, nh, max_nk]
    const int nh,
    const int nh_k,
    const int max_nk,
    const int nprobe
) {
    extern __shared__ index_t shared_vars[];
    index_t* cen_ptr = shared_vars;
    index_t* current_len_ptr = cen_ptr + 1;
    index_t* len_cumsum_ptr = current_len_ptr + 1;
    index_t* start_ptr = len_cumsum_ptr + 1;
    index_t* end_ptr = start_ptr + 1;

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int np = blockIdx.z;
    const int tid = threadIdx.x;

	// GQA example: nh=32, nh_k=8, query with h=(0,1,2,3),(4,5,6,7) will attend to key_codes with hk=0,1
	const int hk = h / (nh / nh_k);

    if (tid == 0) {
        *cen_ptr = select_nprobe[b * nh * nprobe + h * nprobe + np];
        *current_len_ptr = ivf_len[b * nh_k * Nls + hk * Nls + *cen_ptr];
        *len_cumsum_ptr = ivf_len_cumsum[b * nh * nprobe + h * nprobe + np];
        *start_ptr = ivf_start[b * nh_k * Nls + hk * Nls + *cen_ptr];
        *end_ptr = *start_ptr + *current_len_ptr;
    }
    __syncthreads();

    const index_t cen = *cen_ptr;
    const index_t current_len = *current_len_ptr;
    const index_t len_cumsum = *len_cumsum_ptr;
    const index_t start = *start_ptr;
    const index_t end = *end_ptr;

    // Copy every element in the current cluster.
    for (index_t i = tid; i < current_len; i+=blockDim.x) {
        const index_t global_idx = start + i;
        const index_t pos = len_cumsum + i;
        position[b * nh * max_nk + h * max_nk + pos] = global_idx;
    }
}

template
<
	typename cuscalar_t, 
	typename code_t,
	typename index_t,
	int Ns, // number of splits along the nk dimension
	int Nls, // number of cluster
	int Lt, // number of key_codes and value_codes inside a tile.
	int d,
	int M,
	int C
>
__global__ void flash_decoding_split_kernel
(
	const cuscalar_t * __restrict__ ad_lut, // shaped (bs, nh, M, C)
	const code_t * __restrict__ key_codes, // shaped (bs, nh_k, nk, M)
    const int* ivf_total_len,  	// [bs, nh]
	const index_t * __restrict__ position, // shaped (bs, nh, max_nk)
	const code_t * __restrict__ value_codes, // shaped (bs, nh_k, nk, M)
	const cuscalar_t * __restrict__ value_cents, // shaped (nh_k, M, C, d_m)
	cuscalar_t * __restrict__ out, // shaped (bs, nh, Ns+1, d)
	cuscalar_t * __restrict__ lse, // shaped (bs, nh, Ns+1)
	// const cuscalar_t scale, 
	const int bs,
	const int nh,
	const int nh_k,
	const int nk,
	const int max_nk
)
{
	/**
	 * kernel launch info:
	 * grid sized (bs, nh, Ns)
	 * block sized (Lt, 1, 1)
	*/

	using v16_t = typename core::Vector::VectorType<16>::type; // 16 bytes

	const int b = blockIdx.x;
	const int h = blockIdx.y;
	const int sid = blockIdx.z;
	const int tid = threadIdx.x;
	const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrt(d));
	// constexpr int n_warps = d / 32;

    // GQA example: nh=32, nh_k=8, query with h=(0,1,2,3),(4,5,6,7) will attend to key_codes with hk=0,1
	const int hk = h / (nh / nh_k);

    __shared__ cuscalar_t S[Lt]; // regarded as [1, Lt]
	__shared__ cuscalar_t prev_rowmax;
	__shared__ cuscalar_t rowmax;
	__shared__ cuscalar_t prev_sum_exp;
	__shared__ cuscalar_t sum_exp; // denoted as l in the paper https://crfm.stanford.edu/2023/07/17/flash2.html
	__shared__ cuscalar_t online_scale;

	__shared__ cuscalar_t output[d]; // regarded as [1, d] or [1, M, d_m]
	__shared__ __align__(16) code_t local_codes[Lt*M]; 

	if (tid == blockDim.x - 1) {
		prev_rowmax  = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		prev_sum_exp = cs::to_cuscalar<cuscalar_t>(0.0f);
		rowmax       = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		sum_exp      = cs::to_cuscalar<cuscalar_t>(0.0f);
	}

    core::DeviceOps::block_fill_zero<cuscalar_t>(output, d, blockDim.x, tid);
    __syncthreads();

    const int lut_offset = b * (nh*M*C) + h * (M*C); 
	const int value_cent_offset = hk * (d*C); // * (d/M)
	//merge select_nprobe  bs, nh, Ns
	const int len = ivf_total_len[b * nh + h];
	const int Ls = (len + Ns - 1) / Ns;
	// const int Ls = ((((len + Ns - 1) / Ns) + Lt - 1) / Lt) * Lt;

	const int split_j_start = sid * Ls;
	const int split_j_end = min((sid + 1) * Ls, len);

	if (split_j_start >= split_j_end) {
		return;
	}

	code_t key_code = 0;
	// int local_lut_offset = 0;
	v16_t key_code_batch;

	for (int tile_j_start=split_j_start; tile_j_start<split_j_end; tile_j_start+=Lt) {

		const int tile_j_end = min(tile_j_start + Lt, split_j_end);
		const int tile_j_len = tile_j_end - tile_j_start; // <= Lt

		core::DeviceOps::block_copy<code_t, index_t, M>(local_codes, key_codes + b*(nh_k*nk*M)+hk*(nk*M), position + b * (nh*max_nk) + h * max_nk + tile_j_start, tile_j_len*M, blockDim.x, tid);

		__syncthreads();
		// S = scale * q @ KT
		if (tid < tile_j_len) { 
			int local_lut_offset = 0;
			cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);	
			for (int m = 0; m < M / sizeof(v16_t); ++m) {
				local_lut_offset = m * sizeof(v16_t) * C;
				key_code_batch = reinterpret_cast<v16_t&>(local_codes[tid * M + m * sizeof(v16_t)]);
				code_t *key_code_batch_ptr = reinterpret_cast<code_t*>(&key_code_batch);
				for (int i = 0; i < sizeof(v16_t); ++i) {
					key_code = key_code_batch_ptr[i];
					sim = csc::add<cuscalar_t>()(sim, ad_lut[lut_offset + local_lut_offset + i * C + key_code]);
				}
			}
			// The level-1 centroid score can be added here if residual scoring is enabled.
			// sim =  csc::add<cuscalar_t>()(sim, block_d_l1_cent[block_offset]);
			// assert(!isnan(__half2float(sim)));
			S[tid] = csc::mul<cuscalar_t>()(sim, scale);
		} else {
			S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
		}
		__syncthreads();

		if (tid == 0) {
			// reduce S to rowmax
			rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S, Lt);
			rowmax = csc::max<cuscalar_t>()(rowmax, prev_rowmax);
			online_scale = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(prev_rowmax, rowmax));
			prev_rowmax = rowmax;
		}

		__syncthreads();
		
		// subs S with rowmax, exp S
		S[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S[tid], rowmax));

		// output = output * online_scale + S @ V, we decode V on-the-fly
		core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::mul>(output, output, online_scale, d, blockDim.x, tid);
		core::DeviceOps::block_copy<code_t, index_t, M>(local_codes, value_codes + b*(nh_k*nk*M)+hk*(nk*M), position + b * (nh*max_nk) + h * max_nk + tile_j_start, tile_j_len*M, blockDim.x, tid);
		__syncthreads();

		// We have threads tid = 0, 1, 2, ..., Lt-1 and add S (tile_j_len) @ V (tile_j_len, M, d/M) to output (M, d/M)
		// If we parallelize over tile_j_len (which is a natural choice by blockDim.x), we have to use atomicAdd, which
		// will lead to write contention even if we use circular shift over M, as typically tile_j_len > M.
		// And, atomic operation itself is not efficient even without contention. Lock aquirement and release can be costly.
		// So, we parallelize over d and use one single thread to sum up the output on each dimension.
		// This implementation makes Lt=d the most performant choice.

		// Reference path that multiplies by uncompressed values directly.
		// for (int i=tid; i<d; i+=blockDim.x) {
		// 	cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);
		// 	for (int j=tile_j_start; j<tile_j_end; ++j) {
		// 		const cuscalar_t value = static_cast<cuscalar_t>(local_values[(j-tile_j_start)*d + i]);
		// 		sum = csc::add<cuscalar_t>()(sum, csc::mul<cuscalar_t>()(S[j-tile_j_start], value));
		// 	}
		// 	output[i] = csc::add<cuscalar_t>()(output[i], sum);
		// 	// printf("output[%d]: %f\n", i, __half2float(output[i]));
		// }
		for (int i=tid; i<d; i+=blockDim.x) {
			const int m = i / (d/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to m = 0, 0, 1, 1, ..., M-1, M-1
			const int k = i % (d/M); // example for d/m=2: tid = 0, 1, 2, ..., d-1 to k = 0, 1, 0, 1, ..., 0, 1
			cuscalar_t sum = cs::to_cuscalar<cuscalar_t>(0.0f);
			for (int j=tile_j_start; j<tile_j_end; ++j) {
				const int value_code = static_cast<int>(local_codes[(j-tile_j_start)*M + m]);
				sum = csc::add<cuscalar_t>()(sum, csc::mul<cuscalar_t>()(S[j-tile_j_start], value_cents[value_cent_offset + m * C * (d/M) + value_code * (d/M) + k]));
			}
			output[i] = csc::add<cuscalar_t>()(output[i], sum);
		}
		__syncthreads();

		// reduce S to sum_exp
		if (tid == 0) {
			sum_exp = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S, Lt);
		}
		__syncthreads();

		sum_exp = csc::add<cuscalar_t>()(csc::mul<cuscalar_t>()(online_scale, prev_sum_exp), sum_exp);
		prev_sum_exp = sum_exp;
		// __syncthreads();
	}

	const int out_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d) + sid * d;
	core::DeviceOps::block_op<cuscalar_t, core::Scalar::CuScalar::div>(out + out_offset, output, sum_exp, d, blockDim.x, tid);
	if (tid == 0) {
		lse[b * (nh*(Ns+1)) + h * (Ns+1) + sid] = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(sum_exp), rowmax);
	}
}


// template
// <
// 	typename cuscalar_t,
// 	int Ns,
// 	int Lt,
// 	int d
// >
// __global__ void flash_decoding_residual_kernel
// (
// 	const cuscalar_t * __restrict__ query, // shaped (bs, nh, 1, d)
// 	const cuscalar_t * __restrict__ key, // shaped (bs, nh_k, Lt, d)
// 	const cuscalar_t * __restrict__ value, // shaped (bs, nh_k, Lt, d)
// 	const int r, // residual length, 0 < r <= Lt
// 	cuscalar_t * __restrict__ out, // shaped (bs, nh, Ns+1, d)
// 	cuscalar_t * __restrict__ lse, // shaped (bs, nh, Ns+1)
// 	const int bs,
// 	const int nh,
// 	const int nh_k
// )
// {
// 	/** 
// 	 * kernel launch info:
// 	 * grid sized (bs, nh)
// 	 * block sized (d, 1, 1)
// 	*/

// 	static_assert(Lt == d); // in practice Lt=d is the most performant choice
// 	static_assert(Lt == 64 || Lt == 128);

// 	const int b = blockIdx.x;
// 	const int h = blockIdx.y;
// 	const int tid = threadIdx.x;
// 	const int hk = h / (nh / nh_k); // GQA

// 	const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrt(d));
// 	// constexpr int n_warps = d / 32;
	
// 	constexpr int DEN = sizeof(float) / sizeof(cuscalar_t); // scalar density, for example, float -> 1, half -> 2
// 	const int d_pack = d / DEN; // packed dimension

// 	// cuscalar_t S;
// 	__shared__ __align__(4) cuscalar_t S[Lt];
// 	__shared__ __align__(4) cuscalar_t Q[d];
// 	__shared__ __align__(4) cuscalar_t KV[Lt][d+DEN]; // redundant pad to avoid bank conflict on column-wise access
// 	__shared__ cuscalar_t rowmax; // reduce buffer
// 	__shared__ cuscalar_t rowsum; // reduce buffer

// 	// copy query to Q (last d_pack threads)
// 	const int query_offset = b * (nh*1*d) + h * (1*d);
// 	const float *query_ptr_f = reinterpret_cast<const float*>(query + query_offset);
// 	float *Q_ptr_f = reinterpret_cast<float*>(Q);
// 	if (tid >= d - d_pack && tid < d) { // last d_pack threads
// 		Q_ptr_f[tid - (d - d_pack)] = query_ptr_f[tid - (d - d_pack)];
// 	}

// 	// copy key to KV
// 	// given the matrix is squared, we can ensure coalesced memory access by vectorized load
// 	if (tid < d_pack) {
// 		for (int l=0; l<r; ++l) {
// 			const int key_offset = b * (nh_k*Lt*d) + hk * (Lt*d) + l * d;
// 			const float *key_ptr_f = reinterpret_cast<const float*>(key + key_offset);
// 			float *KV_ptr_f = reinterpret_cast<float*>(KV[l]);
// 			KV_ptr_f[tid] = key_ptr_f[tid];
// 		}
// 	}
// 	__syncthreads();


// 	// compute S = scale * Q @ KT
// 	// use one thread to accumulate the result for each element in S
// 	if (tid < r) {
// 		cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);
// 		for (int dpi = 0; dpi < d_pack; ++dpi) {
// 			// load 32-bit at a time
// 			const float q_pack = reinterpret_cast<const float*>(Q)[dpi];
// 			const float k_pack = reinterpret_cast<const float*>(KV[tid])[dpi];
			
// 			// reinterpret as cuscalar_t
// 			const cuscalar_t *q_cu = reinterpret_cast<const cuscalar_t*>(&q_pack);
// 			const cuscalar_t *k_cu = reinterpret_cast<const cuscalar_t*>(&k_pack);
			
// 			// unroll the process of high density scalar
// 			// Wish there was a super-scalar instruction set for CUDA!
// 			#pragma unroll
// 			for (int i = 0; i < DEN; ++i) {
// 				sim = csc::add<cuscalar_t>()(sim, csc::mul<cuscalar_t>()(q_cu[i], k_cu[i]));
// 			}
// 		}
// 		S[tid] = csc::mul<cuscalar_t>()(sim, scale);
// 	} else {
// 		S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
// 	}
// 	__syncthreads();

// 	// copy value to KV
// 	// given the matrix is squared, we can ensure coalesced memory access by vectorized load
// 	if (tid < d_pack) {
// 		for (int l=0; l<r; ++l) {
// 			const int value_offset = b * (nh_k*Lt*d) + hk * (Lt*d) + l * d;
// 			const float *value_ptr_f = reinterpret_cast<const float*>(value + value_offset);
// 			float *KV_ptr_f = reinterpret_cast<float*>(KV[l]);
// 			KV_ptr_f[tid] = value_ptr_f[tid];
// 		}
// 	}

// 	// softmax and lse of S
// 	{
// 		// reduce max of S to rowmax
// 		if (tid == 0) {
// 			rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S, Lt);
// 		}
// 		__syncthreads();
		
// 		// subtract rowmax from S, exp S
// 		S[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S[tid], rowmax));
// 		__syncthreads();

// 		// reduce S to rowsum
// 		if (tid == 0) {
// 			rowsum = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S, Lt);
// 		}

// 		// compute lse, write to HBM
// 		if (tid == 0) {
// 			auto local_lse = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(rowsum), rowmax);
// 			lse[b * (nh*(Ns+1)) + h * (Ns+1) + Ns] = local_lse;
// 		}
// 		__syncthreads(); // unnecessary

// 		// div rowsum from S, get softmax
// 		S[tid] = csc::div<cuscalar_t>()(S[tid], rowsum);
// 		__syncthreads();
// 	}

// 	// compute output
// 	float *O_f = reinterpret_cast<float*>(Q); // sram reuse, just for readability
// 	if (tid < d_pack) {
// 		float o_pack;
// 		cuscalar_t *o_cu = reinterpret_cast<cuscalar_t*>(&o_pack);

// 		// init o_cu to zero
// 		#pragma unroll
// 		for (int i = 0; i < DEN; ++i) {
// 			o_cu[i] = cs::to_cuscalar<cuscalar_t>(0.0f);
// 		}

// 		for (int l=0; l<r; ++l) {
// 			// load value from KV, 32-bit at a time
// 			const float v_pack = reinterpret_cast<const float*>(KV[l])[tid];

// 			// reinterpret as cuscalar_t
// 			const cuscalar_t *v_cu = reinterpret_cast<const cuscalar_t*>(&v_pack);

// 			// unroll the process of high density scalar
// 			// o_cu[i] = o_cu[i] + S[l] * v_cu[i]
// 			const cuscalar_t s = S[l];
// 			#pragma unroll
// 			for (int i = 0; i < DEN; ++i) {
// 				o_cu[i] = csc::add<cuscalar_t>()(o_cu[i], csc::mul<cuscalar_t>()(s, v_cu[i]));
// 			}
// 		}
// 		O_f[tid] = o_pack;
// 	}
// 	__syncthreads();

// 	// write output to HBM
// 	const int out_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d) + Ns * d;
// 	float *out_ptr_f = reinterpret_cast<float*>(out + out_offset);
// 	if (tid < d_pack) {
// 		out_ptr_f[tid] = O_f[tid];
// 	}
// }

template<
    typename cuscalar_t,
    int Ns,
    int Lt,
    int d
>
__global__ void flash_decoding_residual_kernel
(
    const cuscalar_t * __restrict__ query, // shaped (bs, nh, 1, d)
    const cuscalar_t * __restrict__ key, // shaped (bs, nh_k, r, d) - uses the runtime residual length
    const cuscalar_t * __restrict__ value, // shaped (bs, nh_k, r, d) - uses the runtime residual length
    const int r, // residual length, 0 < r <= Lt
    cuscalar_t * __restrict__ out, // shaped (bs, nh, Ns+1, d)
    cuscalar_t * __restrict__ lse, // shaped (bs, nh, Ns+1)
    const int bs,
    const int nh,
    const int nh_k
)
{
    /** 
     * kernel launch info:
     * grid sized (bs, nh)
     * block sized (d, 1, 1)
    */

    // The KV length is the runtime value r, so an Lt-length assertion is unnecessary.
    // static_assert(Lt == d);
    static_assert(Lt == 64 || Lt == 128);

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int hk = h / (nh / nh_k); // GQA

    const cuscalar_t scale = cs::to_cuscalar<cuscalar_t>(1.0f / sqrt(d));
    
    constexpr int DEN = sizeof(float) / sizeof(cuscalar_t); 
    const int d_pack = d / DEN;

    __shared__ __align__(4) cuscalar_t S[Lt];
    __shared__ __align__(4) cuscalar_t Q[d];
    __shared__ __align__(4) cuscalar_t KV[Lt][d+DEN]; // Preserve the original shared-memory allocation.
    __shared__ cuscalar_t rowmax; 
    __shared__ cuscalar_t rowsum;

    // Copy the query into shared memory.
    const int query_offset = b * (nh*1*d) + h * (1*d);
    const float *query_ptr_f = reinterpret_cast<const float*>(query + query_offset);
    float *Q_ptr_f = reinterpret_cast<float*>(Q);
    if (tid >= d - d_pack && tid < d) {
        Q_ptr_f[tid - (d - d_pack)] = query_ptr_f[tid - (d - d_pack)];
    }

    // Copy keys into shared memory using the runtime residual stride.
    if (tid < d_pack) {
        for (int l=0; l<r; ++l) {
            // The key layout is [bs, nh_k, r, d].
            const int key_offset = b * (nh_k*r*d) + hk * (r*d) + l * d;
            const float *key_ptr_f = reinterpret_cast<const float*>(key + key_offset);
            float *KV_ptr_f = reinterpret_cast<float*>(KV[l]);
            KV_ptr_f[tid] = key_ptr_f[tid];
        }
    }
    __syncthreads();

    // Compute S = scale * Q @ K^T for the r residual tokens.
    if (tid < r) {
        cuscalar_t sim = cs::to_cuscalar<cuscalar_t>(0.0f);
        for (int dpi = 0; dpi < d_pack; ++dpi) {
            const float q_pack = reinterpret_cast<const float*>(Q)[dpi];
            const float k_pack = reinterpret_cast<const float*>(KV[tid])[dpi];
            
            const cuscalar_t *q_cu = reinterpret_cast<const cuscalar_t*>(&q_pack);
            const cuscalar_t *k_cu = reinterpret_cast<const cuscalar_t*>(&k_pack);
            
            #pragma unroll
            for (int i = 0; i < DEN; ++i) {
                sim = csc::add<cuscalar_t>()(sim, csc::mul<cuscalar_t>()(q_cu[i], k_cu[i]));
            }
        }
        S[tid] = csc::mul<cuscalar_t>()(sim, scale);
    } else {
        S[tid] = cs::to_cuscalar<cuscalar_t>(-CUDART_INF_F);
    }
    __syncthreads();

    // Copy values into shared memory using the runtime residual stride.
    if (tid < d_pack) {
        for (int l=0; l<r; ++l) {
            // The value layout is [bs, nh_k, r, d].
            const int value_offset = b * (nh_k*r*d) + hk * (r*d) + l * d;
            const float *value_ptr_f = reinterpret_cast<const float*>(value + value_offset);
            float *KV_ptr_f = reinterpret_cast<float*>(KV[l]);
            KV_ptr_f[tid] = value_ptr_f[tid];
        }
    }

    // Compute softmax and log-sum-exp.
    {
        if (tid == 0) {
            rowmax = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(S, Lt);
        }
        __syncthreads();
        
        S[tid] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(S[tid], rowmax));
        __syncthreads();

        if (tid == 0) {
            rowsum = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(S, Lt);
        }

        if (tid == 0) {
            auto local_lse = csc::add<cuscalar_t>()(csc::log<cuscalar_t>()(rowsum), rowmax);
            lse[b * (nh*(Ns+1)) + h * (Ns+1) + Ns] = local_lse;
        }
        __syncthreads();

        S[tid] = csc::div<cuscalar_t>()(S[tid], rowsum);
        __syncthreads();
    }

    // Compute the output over the r residual tokens.
    float *O_f = reinterpret_cast<float*>(Q);
    if (tid < d_pack) {
        float o_pack;
        cuscalar_t *o_cu = reinterpret_cast<cuscalar_t*>(&o_pack);

        #pragma unroll
        for (int i = 0; i < DEN; ++i) {
            o_cu[i] = cs::to_cuscalar<cuscalar_t>(0.0f);
        }

        for (int l=0; l<r; ++l) {
            const float v_pack = reinterpret_cast<const float*>(KV[l])[tid];
            const cuscalar_t *v_cu = reinterpret_cast<const cuscalar_t*>(&v_pack);
            const cuscalar_t s = S[l];
            
            #pragma unroll
            for (int i = 0; i < DEN; ++i) {
                o_cu[i] = csc::add<cuscalar_t>()(o_cu[i], csc::mul<cuscalar_t>()(s, v_cu[i]));
            }
        }
        O_f[tid] = o_pack;
    }
    __syncthreads();

    // Write the output to global memory.
    const int out_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d) + Ns * d;
    float *out_ptr_f = reinterpret_cast<float*>(out + out_offset);
    if (tid < d_pack) {
        out_ptr_f[tid] = O_f[tid];
    }
}

template
<
	typename cuscalar_t,
	int Ns,
	int d
>
__global__ void flash_decoding_reduce_kernel
(
	const cuscalar_t * __restrict__ src, // shaped (bs, nh, Ns+1, d)
	const cuscalar_t * __restrict__ lse, // shaped (bs, nh, Ns+1)
	cuscalar_t * __restrict__ dst, // shaped (bs, nh, 1, d)
	const int bs,
	const int nh
)
{
	/**
	 * kernel launch info:
	 * grid sized (bs, nh)
	 * block sized (d, 1, 1)
	 * shared memory: 
	 * - L: max lse in a block, sizeof(cuscalar_t)
	 * - sum_buffer: sum of exps in a block, sizeof(cuscalar_t) * (Ns+1)
	 * - scaling_denom: sizeof(cuscalar_t)
	*/

	__shared__ cuscalar_t L; // max lse in a block
	__shared__ cuscalar_t sum_buffer[Ns+1]; // sum of exps in a block
	__shared__ cuscalar_t scaling_denom;

	const int b = blockIdx.x;
	const int h = blockIdx.y;
	const int tid = threadIdx.x;
	// constexpr int n_warps = d / 32;

	const int src_offset = b * (nh*(Ns+1)*d) + h * ((Ns+1)*d);
	const int lse_offset = b * (nh*(Ns+1)) + h * (Ns+1);
	const int dst_offset = b * (nh*1*d) + h * (1*d) + 0 * d;

	// L = max(lse[b][h])
	if (tid == 0) {
		L = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::MaxReduction>(lse + lse_offset, Ns+1);
	}
	__syncthreads();

	for (int i=tid; i<Ns+1; i+=blockDim.x) {
		sum_buffer[i] = csc::exp<cuscalar_t>()(csc::sub<cuscalar_t>()(lse[lse_offset + i], L));
	}
	__syncthreads();

	// scaling_denom = sum(sum_buffer)
	if (tid == 0) {
		scaling_denom = core::DeviceOps::single_thread_reduce<cuscalar_t, core::Reduction::SumReduction>(sum_buffer, Ns+1);
	}
	__syncthreads();

	// we assume dst is already filled with zeros
	for (int i=0; i<Ns+1; ++i) {
		dst[dst_offset + tid] = csc::add<cuscalar_t>()(dst[dst_offset + tid], csc::mul<cuscalar_t>()(src[src_offset + i*d + tid], csc::div<cuscalar_t>()(sum_buffer[i], scaling_denom)));
		// assert(!isnan(__half2float(dst[dst_offset + tid])));
	}
}

template 
<
    typename cuscalar_t,
    int d,
    int M,
    int C
>
__global__ void ad_lut_kernel
(
    const cuscalar_t * __restrict__ query_states, // shaped (bs, nh, q_len, d)
    const cuscalar_t * __restrict__ key_cents,    // shaped (nh_k, C, M, d//M)
    cuscalar_t * __restrict__ ad_lut, // shaped (bs, nh, M, C)
    const int bs,
    const int nh,
    const int nh_k
)
{
    // grid sized  (bs, nh, C)
    // block sized (M, 1, 1)

    using v16_t = typename core::Vector::VectorType<16>::type; // 16 bytes

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int sid = blockIdx.z;
	const int tid = threadIdx.x;

    // GQA example: nh=32, nh_k=8, query with h=(0,1,2,3),(4,5,6,7) will attend to key_codes with hk=0,1
	const int hk = h / (nh / nh_k);

	constexpr int sub_d = d / M;  // sub_d == 2
	// Compute the query and key base addresses.
    // query_states uses [bs, nh, d]; each thread handles one aligned pair of half values.
    const int query_offset = b * nh * d + h * d + tid * sub_d;
    const int key_offset   = hk * d * C  + sid * d + tid * sub_d;

    // Load two aligned FP16 values at once with __half2.
    const __half2* query_ptr = reinterpret_cast<const __half2*>(query_states + query_offset);
    const __half2* key_ptr   = reinterpret_cast<const __half2*>(key_cents  + key_offset);

    // Load the operands and multiply.
    __half2 q_val = query_ptr[0];
    __half2 k_val = key_ptr[0];

    // Use the vectorized half2 multiply.
    __half2 prod = __hmul2(q_val, k_val);

    // Horizontally sum the two FP16 products.
    __half sum = __hadd(__low2half(prod), __high2half(prod));

    // Store the result in the [bs, nh, M, C] AD-LUT layout.
    const int out_idx = b * nh * M * C + h * M * C + tid * C + sid;
    ad_lut[out_idx] = sum;
}