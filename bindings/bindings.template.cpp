#include <cstdint>
#include <torch/extension.h>

using u8 = uint8_t;
using u16 = uint16_t;
using f16 = at::Half;
using f32 = float;
#define declare_flash_decoding_allocated_buffer(T, code_alias, indexT, Nsv, Nlsv, Ltv, dv, Mv, Cv) \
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
	)
