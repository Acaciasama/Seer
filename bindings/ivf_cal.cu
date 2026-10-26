#include "Kernel.cuh"
#include "IvfKernel.cuh"
#include <utility>
#include <torch/extension.h>
#include <iostream>
#include <ATen/ATen.h>
#include <limits>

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

torch::Tensor calculate_ivf(
    const torch::Tensor& query_states,
    const torch::Tensor& l1_cent,
    const torch::Tensor& mask_empty,
    torch::Tensor d_l1_cent,
    torch::Tensor l1_cent_range,
    int n_kv_heads,
    int num_group,
    int nprobe
    // int Nls,
    // int d
) {
    check_cuda_tensor(query_states, "query_states", torch::kFloat16);
    check_cuda_tensor(l1_cent, "l1_cent", torch::kFloat16);
    check_cuda_tensor(mask_empty, "mask_empty", torch::kBool);
    check_cuda_tensor(d_l1_cent, "d_l1_cent", torch::kFloat16);
    check_cuda_tensor(l1_cent_range, "l1_cent_range", torch::kUInt16);
    TORCH_CHECK(query_states.size(-1) == 128, "query_states must have head dimension 128");
    TORCH_CHECK(l1_cent.size(-2) == 512 && l1_cent.size(-1) == 128,
                "l1_cent must have shape [n_kv_heads, 512, 128]");
    TORCH_CHECK(nprobe > 0 && nprobe <= 512 && nprobe % 4 == 0,
                "nprobe must be a positive multiple of 4 no greater than 512");

    // 1. Reshape the query tensor.
    // auto query_grouped = query_states.view({
    //     query_states.size(0), 
    //     n_kv_heads,
    //     num_group,
    //     query_states.size(-1)
    // });

    // 2. Compute centroid scores with einsum.
    // auto d_l1_cent = torch::einsum("bhqk,hjk->hqj", {query_grouped, l1_cent});
    
    CUDA_CHECK(cudaPeekAtLastError());
 
    using scalar_t = at::Half;
    using cuscalar_t = typename cs::at2cu<scalar_t>::type;

    const int bs = query_states.size(0);
	const int nh = query_states.size(1);
	const int nh_k = l1_cent.size(0);
    const int Nls = 512;
    const int d = 128;
    // Configure the grid and blocks with one warp as the compute unit.
    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = 4; // Four warps per block.
    CUDA_CHECK(cudaPeekAtLastError());

    {
        dim3 ivf_grid(bs, nh, (Nls + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
        dim3 ivf_block(WARP_SIZE * WARPS_PER_BLOCK, 1, 1);

        compute_cent_kernel_warp<cuscalar_t, Nls, d><<<ivf_grid, ivf_block>>>(
            reinterpret_cast<cuscalar_t*>(query_states.data_ptr<scalar_t>()),
            reinterpret_cast<cuscalar_t*>(l1_cent.data_ptr<scalar_t>()),
            reinterpret_cast<cuscalar_t*>(d_l1_cent.data_ptr<scalar_t>()),
            mask_empty.data_ptr<bool>(),
            bs,
            nh,
            nh_k
        );
		CUDA_CHECK(cudaPeekAtLastError());
    }

    // Select the top-k centroids.
    // auto topk = torch::topk(d_l1_cent, nprobe, -1, true, true);
    // auto l1_cent_range = std::get<1>(topk).squeeze_(2).to(torch::kUInt16);

    {
        dim3 topk_grid(bs, nh, 1);
        dim3 topk_block(WARP_SIZE * WARPS_PER_BLOCK, 1, 1);

        uint16_topk_kernel<cuscalar_t, Nls><<<topk_grid, topk_block>>>(
            reinterpret_cast<cuscalar_t*>(d_l1_cent.data_ptr<scalar_t>()),
            l1_cent_range.data_ptr<uint16_t>(),
            bs,
            nh,
            nprobe
        );
		CUDA_CHECK(cudaPeekAtLastError());
    }

    return l1_cent_range;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cal", &calculate_ivf, "ivf calculate");
}