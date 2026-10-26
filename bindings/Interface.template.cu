#include "Kernel.cuh"
#include <utility>

#define CUDA_CHECK(expression) check_cuda((expression), __FILE__, __LINE__)
inline void check_cuda(cudaError_t error, const char* file, int line) {
    TORCH_CHECK(error == cudaSuccess, "CUDA error at ", file, ":", line, ": ", cudaGetErrorString(error));
}

using u8 = uint8_t;
using u16 = uint16_t;
using f16 = core::Scalar::AtScalar::f16;

inline void check_cuda_tensor(
    const torch::Tensor& tensor,
    const char* name,
    c10::ScalarType dtype
) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " must have dtype ", dtype);
}

template
<
	typename scalar_t,
	typename code_t,
	typename index_t,
	const int Ns,
	const int Nls,
	const int Lt,
	const int d,
	const int M,
	const int C
>
torch::Tensor flash_decoding_allocated_buffer
(
	const torch::Tensor query, // shaped (bs, nh, 1, d)
	const torch::Tensor key_codes, // shaped (bs, nh_k, nk, M)
	const torch::Tensor key_cents, // shaped (nh_k, M, C, d/M)
	const torch::Tensor ad_lut,

	const torch::Tensor select_nprobe, // shaped (bs, nh_k, nprobe)
	const torch::Tensor ivf_start, // shaped (bs, nh_k, Nls)
	const torch::Tensor ivf_len, // shaped (bs, nh_k, Nls)

	const torch::Tensor ivf_len_cumsum_out, // shaped (bs, nh_k, nprobe)
	const torch::Tensor ivf_total_len_out, // shaped (bs, nh_k)
	const torch::Tensor position_out, // shaped (bs, nh_k, max_nk)

	const torch::Tensor value_codes, // shaped (bs, nh_k, nk, M)
	const torch::Tensor value_cents, // shaped (nh_k, M, C, d/M)

	const torch::Tensor key_residuals, // shaped (bs, nh_k, Lt, d)
	const torch::Tensor value_residuals, // shaped (bs, nh_k, Lt, d)
	const int r, // residual length, 0 < r <= Lt
	
	const torch::Tensor partial_out_buffer, // shaped (bs, nh, Ns+1, d)
	const torch::Tensor partial_lse_buffer  // shaped (bs, nh, Ns+1)
)
{
    const auto scalar_dtype = c10::CppTypeToScalarType<scalar_t>::value;
    check_cuda_tensor(query, "query", scalar_dtype);
    check_cuda_tensor(key_codes, "key_codes", torch::kUInt8);
    check_cuda_tensor(key_cents, "key_cents", scalar_dtype);
    check_cuda_tensor(ad_lut, "ad_lut", scalar_dtype);
    check_cuda_tensor(select_nprobe, "select_nprobe", torch::kUInt16);
    check_cuda_tensor(ivf_start, "ivf_start", torch::kUInt16);
    check_cuda_tensor(ivf_len, "ivf_len", torch::kUInt16);
    check_cuda_tensor(ivf_len_cumsum_out, "ivf_len_cumsum_out", torch::kInt32);
    check_cuda_tensor(ivf_total_len_out, "ivf_total_len_out", torch::kInt32);
    check_cuda_tensor(position_out, "position_out", torch::kUInt16);
    check_cuda_tensor(value_codes, "value_codes", torch::kUInt8);
    check_cuda_tensor(value_cents, "value_cents", scalar_dtype);
    check_cuda_tensor(key_residuals, "key_residuals", scalar_dtype);
    check_cuda_tensor(value_residuals, "value_residuals", scalar_dtype);
    check_cuda_tensor(partial_out_buffer, "partial_out_buffer", scalar_dtype);
    check_cuda_tensor(partial_lse_buffer, "partial_lse_buffer", scalar_dtype);
    TORCH_CHECK(query.size(-1) == d, "query must have head dimension ", d);
    TORCH_CHECK(r >= 0 && r <= Lt, "r must be between 0 and ", Lt);

	const int bs = query.size(0);
	const int nh = query.size(1);
	const int nh_k = key_codes.size(1);
	const int nk = key_codes.size(2);
	const int np = select_nprobe.size(2);
    const int max_nk = position_out.size(2);

	// const int Ls = (nk + Ns - 1) / Ns; // number of key_codes and value_codes inside a split.
	// const int threshold = (nk + Nls - 1) / Nls;

	// compute ad_lut, shaped (bs, nh, M, 1, C). Could also be implemented as a custom CUDA kernel.
	// but come on, this is just a simple matmul. torch handles it well.
	// query    shaped (nh, q_len, dim)
	// key_cent shaped (M, C, d/M)

	// auto query_divided = query.reshape({nh, -1, M, d/M});

	// auto ad_lut_naive = at::einsum("hqik,hjik->hqji", {query_divided, key_cents});

	// convert torch type to cuda type
	using cuscalar_t = typename cs::at2cu<scalar_t>::type;

	{
		dim3 lut_grid(bs, nh, C);
		dim3 lut_block(M, 1, 1);

		ad_lut_kernel<cuscalar_t, d, M, C><<<lut_grid, lut_block>>>(
			reinterpret_cast<cuscalar_t*>(query.data_ptr<scalar_t>()),
			reinterpret_cast<cuscalar_t*>(key_cents.data_ptr<scalar_t>()),
			reinterpret_cast<cuscalar_t*>(ad_lut.data_ptr<scalar_t>()),
			bs,
			nh,
			nh_k
		);
		CUDA_CHECK(cudaPeekAtLastError());
	}
	// auto d_l1_cent = at::einsum("bhqk,hjk->hqj",{query, l1_cents});
	// query_divided = torch::Tensor(); // release memory

	int *ivf_len_cumsum = reinterpret_cast<int*>(ivf_len_cumsum_out.data_ptr<int>());
	int *ivf_total_len = reinterpret_cast<int*>(ivf_total_len_out.data_ptr<int>());
    {
        dim3 prefix_grid(bs, nh, 1);
        dim3 prefix_blocks(np, 1, 1);  // Round up to 32
        size_t shared_size = np * sizeof(index_t);
    
        compute_prefix_sum_kernel<index_t, Nls><<<prefix_grid, prefix_blocks, shared_size>>>(
            ivf_len.data_ptr<index_t>(), 
			select_nprobe.data_ptr<index_t>(), 
			ivf_len_cumsum, 
			ivf_total_len,
			nh,
			nh_k, 
			np
        );
		CUDA_CHECK(cudaPeekAtLastError());
    }

	index_t *position = reinterpret_cast<index_t*>(position_out.data_ptr<index_t>());
	{
		dim3 mapping_grid(bs, nh, np);
		dim3 mapping_block(128, 1, 1);
        size_t shared_size = 5 * sizeof(index_t);  // For shared_vars

		mapping_merge<index_t, Ns, Nls><<<mapping_grid, mapping_block, shared_size>>>( 
			ivf_start.data_ptr<index_t>(),
			ivf_len.data_ptr<index_t>(),
			select_nprobe.data_ptr<index_t>(),
			ivf_len_cumsum, 
			position,
			nh,
			nh_k,
			max_nk,
			np
		);
		CUDA_CHECK(cudaPeekAtLastError());
	}

	cuscalar_t *partial_out = reinterpret_cast<cuscalar_t*>(partial_out_buffer.data_ptr<scalar_t>());
	cuscalar_t *partial_lse = reinterpret_cast<cuscalar_t*>(partial_lse_buffer.data_ptr<scalar_t>());
	{
		dim3 split_grid(bs, nh, Ns);
		dim3 split_block(Lt, 1, 1);
		flash_decoding_split_kernel<cuscalar_t, code_t, index_t, Ns, Nls, Lt, d, M, C><<<split_grid, split_block>>>(
			reinterpret_cast<const cuscalar_t*>(ad_lut.data_ptr<scalar_t>()),
			// reinterpret_cast<const cuscalar_t*>(ad_lut_naive.data_ptr<scalar_t>()),
			key_codes.data_ptr<code_t>(),
			ivf_total_len,
			position,
			value_codes.data_ptr<code_t>(),
			reinterpret_cast<const cuscalar_t*>(value_cents.data_ptr<scalar_t>()),
			partial_out,
			partial_lse,
			bs,
			nh,
			nh_k,
			nk,
			max_nk
		);
		CUDA_CHECK(cudaPeekAtLastError());
	}

	// ad_lut = torch::Tensor(); // release memory
	// d_l1_cent = torch::Tensor(); // release memory


	// Fill partial_out[:, :, -1] and partial_lse[:, :, -1]
	if(r > 0) {
		{
			dim3 residual_grid(bs, nh);
			dim3 residual_block(d, 1, 1);
			flash_decoding_residual_kernel<cuscalar_t, Ns, Lt, d><<<residual_grid, residual_block>>>(
				reinterpret_cast<const cuscalar_t*>(query.data_ptr<scalar_t>()),
				reinterpret_cast<const cuscalar_t*>(key_residuals.data_ptr<scalar_t>()),
				reinterpret_cast<const cuscalar_t*>(value_residuals.data_ptr<scalar_t>()),
				r,
				partial_out,
				partial_lse,
				bs,
				nh,
				nh_k
			);
			CUDA_CHECK(cudaPeekAtLastError());
		}	
	}	


	// 	CUDA_CHECK(cudaPeekAtLastError());
	// }
		
	torch::Tensor out = torch::zeros({bs, nh, 1, d}, query.options());
	{
		dim3 reduce_grid(bs, nh);
		dim3 reduce_block(d, 1, 1);
		flash_decoding_reduce_kernel<cuscalar_t, Ns, d><<<reduce_grid, reduce_block>>>(
			partial_out,
			partial_lse,
			reinterpret_cast<cuscalar_t*>(out.data_ptr<scalar_t>()),
			bs,
			nh
		);
		CUDA_CHECK(cudaPeekAtLastError());
	}
	
	return out;
}

#define register_flash_decoding_allocated_buffer(T, code_alias, indexT, Nsv, Nlsv, Ltv, dv, Mv, Cv) \
	torch::Tensor flash_decoding_allocated_buffer_##T##code_alias##indexT##_Ns##Nsv##Nls##Nlsv##Lt##Ltv##d##dv##M##Mv##C##Cv( \
		const torch::Tensor query, \
		const torch::Tensor key_codes, \
		const torch::Tensor key_cents, \
		const torch::Tensor ad_lut, \
		const torch::Tensor select_nprobe, \
		const torch::Tensor ivf_start, \
		const torch::Tensor ivf_len, \
		const torch::Tensor ivf_len_cumsum_out,  \
		const torch::Tensor ivf_total_len_out, 	\
		const torch::Tensor position_out,	\
		const torch::Tensor value_codes, \
		const torch::Tensor value_cents, \
		const torch::Tensor key_residuals, \
		const torch::Tensor value_residuals, \
		const int r, \
		const torch::Tensor partial_out_buffer, \
		const torch::Tensor partial_lse_buffer \
	) { \
		return flash_decoding_allocated_buffer<T, code_alias, indexT, Nsv, Nlsv, Ltv, dv, Mv, Cv>( \
			query, \
			key_codes, \
			key_cents, \
			ad_lut, \
			select_nprobe, \
			ivf_start, \
			ivf_len, \
			ivf_len_cumsum_out,  \
			ivf_total_len_out, 	\
			position_out,	\
			value_codes, \
			value_cents, \
			key_residuals, \
			value_residuals, \
			r, \
			partial_out_buffer, \
			partial_lse_buffer \
		); \
}
